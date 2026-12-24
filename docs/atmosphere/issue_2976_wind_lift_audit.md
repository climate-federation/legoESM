# Issue 2976: wind-lift audit

Status: audit complete; root cause unresolved. No production fix is validated or implemented.
Every candidate fails the registered joint corner criterion on both grids.

The shared lift has no supported production atmosphere caller. It remains
live in the cube ocean, so repository-wide retirement is not justified.

## Pre-registration (2026-12-24, before numerical execution)

Initial source: `0dec7d99dd5957239335729286b15db1a8c96cec`.
Run C24/C48/C96 on SLURM CPU with `PrecisionPolicy.fp64()` and float64
grids, metrics and winds. Use the existing equiangular grid to reproduce the
issue; this is not the live ocean's ed grid. No production config changes.

Fields: the existing 30 m/s axial solid body and degree-two streamfunction
`psi = 30 R x z`. Cartesian velocities are `30(-y,x,0)` and
`30(xy,z*z-x*x,-yz)`; curls are `60 z/R` and `-180 xz/R`.
First validate exact corner samples through the existing curl: positive
area-weighted correlation with analytic curl and decreasing area RMS under
refinement. Sign reversal must fail the sign control. Otherwise withhold
attribution.

Report global area RMS, RMS/max on the four vertex-adjacent cells per face,
interior RMS excluding one full rim, maps, and `log2(E_N/E_2N)` order.
Arms: baseline; three non-diagonal local halo samples at vertices; Cartesian
four-point average everywhere; Cartesian mean of the three nearest physical
cell centres at vertices only. The last must preserve all nonvertex values
exactly. These are diagnostic arms, not approved production fixes.

Confirm a candidate corner-floor explanation only if corner RMS decreases
on both refinement intervals for both fields. Joint representation/weighting
arms cannot attribute exclusive ownership. A full Cartesian replacement
changes interiors and is ineligible to ship under the stated constraint.

Measure source versus corner-averaged Cartesian wind-view kinetic energy
and three-component angular momentum integrated with areas, per unit column
mass. These are representation diagnostics, not closed timestep budgets.
Report amplitude-gradient residual against the quadratic energy derivative.

Choices for later vote: equiangular reproduction versus ed live-ocean grid
(reproduction); degree-two non-zonal field versus tilted solid body (degree
two); four corner cells versus wider mask (exact support); one-rim interior
versus fixed distance (stencil support); physical versus interpolated three
neighbours (both diagnostic arms); full versus corner-only Cartesian averaging
(both arms, full ineligible to ship). No numerical tolerance introduced.
Report filename chosen here because no explicit filename was supplied.

## Results

Final measured results follow the source audit. Protocols were committed
before their respective runs; the first failed control is retained.

## Second pre-registration: corner frame and live-ocean grid

The first run (`2f0b342369`, job 30214351) passed its original controls,
but its non-zonal exact-corner global RMS was 3759.802388, 3.486501,
0.871804 in units of 1e-9/s. That is not second-order convergence across
both intervals. Attribution is WITHHELD. Original JSON is retained as
`issue2976_initial_results.json` in the campaign folder.

Source inspection and two independent reviews identify a frame inconsistency:
corner angles use the extended lattice's longitude/latitude
(`cubed_sphere_cdgrid.py:940-974`); stored corner coordinates use an independent
lattice (`:811-815`). Near a pole the longitude of a roundoff-size Cartesian
position can differ by order one. Pairing those coordinates with that angle
therefore need not be a coherent physical basis. Production gradient-basis
reconstruction at `:1481-1493` uses that same pair: this is also a separate
production metadata finding, not solely a probe issue. No production edit.

Before rerunning: reuse the existing coordinate-map helper on precisely the
extended lattice used to define angles for diagnostic Cartesian project and
unproject. Keep physical sampling coordinates and production metrics fixed.
Record the discrepancy between the stored and coherent Cartesian bases;
retain original exact-control errors beside corrected ones. Exact-corner
area error must have observed order between 1 and 3 on BOTH intervals (a
broad bracket around the known second-order stencil); this SAME gate must
reject the measured original C24 non-zonal artifact. No original production
test tolerance changes. Alternatives: sign/monotonicity alone (demonstrated
insufficient), or exactly order 2 (unjustified at finite resolution). This
choice is disclosed for vote; both reviewers accepted a coherent-frame
correction for diagnostics.

Repeat identical arms and resolutions on BOTH equiangular (reproduction)
and ed (live-ocean geometry) grids. Separate output files prevent mixing them.
This adds a grid-geometry comparison, not a production config change. Reuse
the native ed extended-coordinate helper there. Improved diagnostic curl
alone does not authorize a physics patch or a conservation claim.

Two additional diagnostic controls are selected after inspecting the first
run, before the second run: `cartesian_four_corner` copies only vertex
values from the full Cartesian arm; `cartesian_three_halo` averages three
non-diagonal Cartesian scalar-halo samples at vertices. Both preserve
nonvertex baseline winds exactly. The four-versus-three Cartesian comparison
holds representation and unaffected winds fixed; three-halo versus three
physical centres tests the effect of side-halo sampling. Alternatives were
retaining only the original joint interventions (insufficient separation) or
inventing an oracle corner weight (not supported by the edge-only routine).
These additions are adaptive diagnostics, not original pre-registered arms.

Precompute review amendments (still before numerical execution): a unit
Cartesian cell with `v=x,u=0` must give exactly unit circulation/area, and
the SAME assertion must reject half amplitude and reversed sign. Also
record spherical exact-control amplitude ratios and orders. Averaged
Cartesian winds can contain radial leakage: report that energy separately;
`ke` denotes raw Cartesian reconstruction energy, not a closed horizontal
energy budget. Require the nearest three centres to lie on three distinct
faces. These strengthen the instrument without changing any production test.

## Step 1: current callers (static source evidence)

`packages/` is the current implementation layout; historical `src/legoesm/`
paths in older notes are not current source locations.

| Requested atmosphere path | Actual implementation | Legacy lift called? |
|---|---|---|
| Cube initialisation | `driver/model_driver.py:13257` calls `dcmip16_initial_state`; `atmosphere/dynamics/gcm/fv3_duo_dynamics.py:873` calls `core/fv3_native_dcmip16_ic.py`, whose `:186-189` builds edge winds directly | No |
| Physics back to native D winds | `atmosphere/dynamics/gcm/fv3_duo_column.py:801` calls `core/fv3_native_physics_coupling.py:822`; `:942`, `:320`, `:88-97` lead to the native two-point Cartesian edge projection | No |
| ERA5 start | `driver/model_driver.py:13674` calls `training/era5_to_state.py:2193`; `:2272` uses the native physics-increment lift on zero winds | No |

All package paths above are under their component's `legoesm/` package.
`driver/config.py:2904-2908` rejects other atmosphere cube cores.
The remaining driver reference at `model_driver.py:8668` is behind
`_persistent_dgrid_active()`: the only production assignment is `False`
at `:2776`, and enabling the retired option raises at `:8613-8614`.
`driver/component_factory.py:1422-1433` also refuses that option.
`driver/compiled_segments.py:3181-3184` requires `persistent_dgrid=True`;
the production driver supplies the false flag, and retired state selection
raises at `compiled_segments.py:4148-4149`.

However, `ocean/dynamics/ocean_pe_cdgrid.py:391,657` calls this SAME shared
operator, via `ocean/dynamics/ocean_model.py:367`, constructed by
`driver/component_factory.py:2057` and `scripts/run/run_omip.py:1994`.
Thus a blanket no-live-caller claim would be false. Do not delete the shared
operator or ocean coverage. Retirement proposal: remove only the unreachable
atmosphere plumbing in a separate finished unit; preserve the ocean helper.
No retirement is implemented in this audit.

## FV3 comparison (source read, not a new Fortran oracle run)

Source used by existing oracles is recorded in
`tests/grids/fixtures/fv3_l40_oracle.json:90`:
`/scratch/b/b381103/fv3_zenodo_8327578/src/atmos_cubed_sphere-symmetryclean`.
`tools/external_ic.F90` SHA256:
`09ff2cba0bb892a1a1076b24ce272d8134d26c4e176e68885a7a0e1b7d799961`.
The local `model/fv_arrays.F90` SHA256 matches the fixture's recorded value
`3015a6a6833357caeef84c7bb6b71abe1b89ecaa253b88222aba98881a7c4ed6`.

| Term | FV3 external_ic.F90 | Existing shared corner lift |
|---|---|---|
| Input exchange | `:3621-3622`, geographic A-grid scalar halo exchange | `grids/halo.py:1235-1244,1299-1315`, local to geographic, scalar halo, back to local at each padded position |
| Representation | `:3631-3633`, geographic to Cartesian via vlon/vlat | `core/operators_cdgrid.py:265-270,281-286`, averages position-dependent local components |
| Averaging | `:3641-3651`, two A cells per edge | Four padded samples per corner |
| Boundary weights | `:3656-3738`, edge_vect_* on non-bounded path only | No edge_vect_* operation |
| Output | `:3583-3584,3742-3751`, edge u(n,n+1), v(n+1,n), projected on edge tangents | Both u,v are corner arrays (n+1,n+1), orthogonal local components |

The default diagonal halo fill (`grids/halo.py:1849-1855`) averages the two
adjacent halo cells. A subsequent four-sample average reuses those two
contributions; it is not an equal average over the three physical cells.
For vectors, position-dependent rotations prevent interpreting the complete
expression as a simple scalar three-cell weighting identity.

The actual Fortran `model/fv_arrays.F90:1512` sets
`bounded_domain = regional OR nested OR duogrid`. Therefore duo implies that
the external_ic edge-weight block is inactive (the converse does not follow).
The production builder `grids/factory.py:210-213` explicitly selects
`use_ext_bundle=True, oracle_conventions=True`; this routes through the
bounded builder at `core/fv3_native_duo_stepper.py:147`.
No binary's resolved namelist was measured here; this is a source-branch
comparison. Do not cite the inactive edge-weight arm as a live duo cause.

A literal cubed_a2d port cannot preserve our output shapes or interior values.
A boundary-only Cartesian reconstruction is an adaptation needing its own
conservation evidence, rather than a literal FV3 corner port.

## Final measured results

CONFIRMED: the shared lift retains a non-converging corner error on both
grids. No tested candidate satisfies the registered two-field/two-interval
criterion. No direct shape-compatible FV3 port was found. The issue is NOT FIXED.

Producer: `74c50d326f18f0b46d5f71fca3a007a1a3b94703`, job `30214430`,
CPU, PrecisionPolicy.fp64, t=0, C24/C48/C96, local halo, avg corner fill.
Probe: `scripts/plot/plot_cube_wind_lift_audit.py`. Artifact root:
`/scratch/b/b381103/issue_logs/campaign_2026-12-24`.
JSONs: `issue2976_results.json` (equiangular), `issue2976_ed_results.json` (ed).

Decisive lines from `logs/i2976_v2.scripts_plot_plot_cube_wind_lift_audit.py.log`:

```text
WT /work/bb1596/b381103/diffESM/wt-i2976 74c50d326f
1 passed in 295.13s (0:04:55)
EXIT 0 scripts/plot/plot_cube_wind_lift_audit.py
```

### Instrument validation

The SAME unit-circulation predicate rejects planted half-amplitude and sign
faults. The spherical sign check rejects reversed exact winds. The stronger
spherical order gate rejects the actual original-frame C24 anomaly; it accepts
the coherent-frame controls below, using unchanged physical locations/metrics.

| Grid | Field | Exact-corner area RMS C24/C48/C96 (1e-9/s) | Orders 24→48 / 48→96 | Amplitude ratios C24/C48/C96 |
|---|---|---|---|---|
| equiangular | solid_body | 4.397955 / 1.100343 / 0.275139 | 1.998879 / 1.999719 | 0.999239591 / 0.999809835 / 0.999952455 |
| equiangular | degree_two | 13.934571 / 3.486501 / 0.871804 | 1.998817 / 1.999704 | 0.998177465 / 0.999544100 / 0.999886008 |
| ed | solid_body | 4.389548 / 1.098017 / 0.274544 | 1.999173 / 1.999793 | 0.999232814 / 0.999808133 / 0.999952029 |
| ed | degree_two | 13.741495 / 3.438023 / 0.859672 | 1.998888 / 1.999722 | 0.998229699 / 0.999557228 / 0.999889295 |

The equiangular C24 basis mismatch is 2 at face/i/j `(4,12,12)` and
`(5,12,12)`: polar face-centre nodes, NOT cube vertices. Maximum componentwise
Cartesian position difference is 1.47105e-15 on the unit sphere; maximum
componentwise coherent i-tangent residual is 3.60822e-16. ED maximum basis
mismatch is 2 at every resolution, with maximum componentwise position
difference <=6.21725e-15 and tangent residual <=3.88578e-16. Saved NPZ
maps retain the mismatch. The prognostic impact of this separate production
metadata inconsistency remains UNMEASURED.

### Before versus physical-three diagnostic candidate

All paired values mean **before → unshipped diagnostic**, not a production
fix. RMS units: 1e-9/s. Corner is the four vertex-adjacent cells per face;
interior excludes one full rim; global RMS is area weighted.

| Grid | Field | C | Corner RMS | Interior RMS | Global area RMS |
|---|---|---:|---|---|---|
| equiangular | solid_body | 24 | 192.214136 → 39.233772 | 11.071460 → 11.071460 | 18.918116 → 11.605731 |
| equiangular | solid_body | 48 | 197.040466 → 20.623889 | 2.791533 → 2.791533 | 8.308907 → 2.926466 |
| equiangular | solid_body | 96 | 201.750557 → 10.626774 | 0.700817 → 0.700817 | 4.064151 → 0.734309 |
| equiangular | degree_two | 24 | 577.293608 → 1.797245 | 36.167798 → 36.167798 | 58.539120 → 36.413751 |
| equiangular | degree_two | 48 | 576.156088 → 9.063465 | 9.124759 → 9.124759 | 24.629698 → 9.163498 |
| equiangular | degree_two | 96 | 582.949628 → 7.067444 | 2.288532 → 2.288532 | 11.791013 → 2.296915 |
| ed | solid_body | 24 | 197.525738 → 145.503768 | 15.861468 → 15.861468 | 23.738698 → 21.976170 |
| ed | solid_body | 48 | 197.829448 → 175.147270 | 3.911311 → 3.911311 | 10.152732 → 9.680151 |
| ed | solid_body | 96 | 198.432318 → 191.240073 | 0.970260 → 0.970260 | 4.835294 → 4.755096 |
| ed | degree_two | 24 | 459.785656 → 555.710683 | 45.493123 → 45.493123 | 61.849198 → 65.308145 |
| ed | degree_two | 48 | 455.007740 → 567.702679 | 11.251788 → 11.251788 | 25.392358 → 27.793172 |
| ed | degree_two | 96 | 457.071990 → 579.359308 | 2.793809 → 2.793809 | 11.886795 → 13.269443 |

Observed orders, using the pre-registered log2 ratio. Each pair is
24→48 / 48→96; a negative order means error increased.

| Grid | Field | Arm | Corner order | Interior order | Global order |
|---|---|---|---|---|---|
| equiangular | solid_body | before | -0.0358 / -0.0341 | 1.9877 / 1.9939 | 1.1870 / 1.0317 |
| equiangular | solid_body | cartesian_three | 0.9278 / 0.9566 | 1.9877 / 1.9939 | 1.9876 / 1.9947 |
| equiangular | degree_two | before | 0.0028 / -0.0169 | 1.9868 / 1.9954 | 1.2490 / 1.0627 |
| equiangular | degree_two | cartesian_three | -2.3343 / 0.3589 | 1.9868 / 1.9954 | 1.9905 / 1.9962 |
| ed | solid_body | before | -0.0022 / -0.0044 | 2.0198 / 2.0112 | 1.2254 / 1.0702 |
| ed | solid_body | cartesian_three | -0.2675 / -0.1268 | 2.0198 / 2.0112 | 1.1828 / 1.0256 |
| ed | degree_two | before | 0.0151 / -0.0065 | 2.0155 / 2.0098 | 1.2844 / 1.0950 |
| ed | degree_two | cartesian_three | -0.0308 / -0.0293 | 2.0155 / 2.0098 | 1.2325 / 1.0666 |

All corner-only arms assert bit-identical nonvertex winds, including the
interior. Full Cartesian-four does not preserve the interior: its maximum
interior C24 change is 0.0265685/0.0264443 m/s on equiangular (solid/degree-two),
and 0.0270271/0.0278534 m/s on ed.

### Discriminating the candidates

Other arms' C96 corner RMS (1e-9/s); full resolution scores are in the JSONs.

| Arm | Equiangular solid | Equiangular degree-two | ED solid | ED degree-two |
|---|---:|---:|---:|---:|
| three_local | 695.137053 | 1017.167405 | 760.403092 | 749.035163 |
| cartesian_four | 334.277923 | 641.344756 | 168.414711 | 510.317806 |
| cartesian_four_corner | 321.905798 | 628.638516 | 113.854497 | 450.048004 |
| cartesian_three_halo | 435.519851 | 845.924525 | 191.240073 | 579.359308 |

- (a) Three local halo samples worsen the corner error: this specific repair
  fails; not every possible halo correction is refuted.
- (b) Cartesian-four-corner versus Cartesian-three-halo holds representation,
  pad and unaffected winds fixed. Removing the diagonal contribution does
  not remove the floor. No missing/duplicated-cell-only cause is confirmed.
- (c) Cartesian averaging alone fails the joint criterion. Physical-three
  differs strongly from halo-three on equiangular, but their ED corner RMS
  scores agree to roundoff. Do not extrapolate the equiangular sampling
  distinction to ED or call it an exclusive basis-error attribution.
- (d) Native FV3 duo excludes the edge-weight block by its source guard; its
  edge output also differs in staggering. No invented corner edge weights
  were tested. Their role in a hypothetical unbounded corner method is
  UNMEASURED, not universally refuted.

### Energy, angular momentum and autodiff

These are area-integrated **raw Cartesian reconstruction** diagnostics at
 t=0, per unit column mass density sigma. K/sigma has units m^4/s^2;
L/sigma has units m^4/s. Reconstructed centre velocity is the existing
four-corner average of coherent Cartesian vectors. Radial leakage energy is
reported separately, not silently counted as horizontal energy. No prognostic
mass/energy/momentum closure is being asserted.

| Grid | Field | C | K_before/K_source − 1 | (K_candidate − K_before)/K_source | Radial K/K_source before → candidate |
|---|---|---:|---:|---:|---|
| equiangular | solid_body | 24 | -3.098091e-03 | 9.205991e-07 | 5.159713e-09 → 5.139445e-09 |
| equiangular | solid_body | 48 | -7.757495e-04 | 5.813550e-08 | 3.251808e-10 → 3.246690e-10 |
| equiangular | solid_body | 96 | -1.940156e-04 | 3.639572e-09 | 2.036367e-11 → 2.035407e-11 |
| equiangular | degree_two | 24 | -1.084795e-02 | 7.667804e-07 | 9.780362e-08 → 9.760310e-08 |
| equiangular | degree_two | 48 | -2.723436e-03 | 4.211808e-08 | 6.139240e-09 → 6.134266e-09 |
| equiangular | degree_two | 96 | -6.815809e-04 | 2.410244e-09 | 3.840828e-10 → 3.839899e-10 |
| ed | solid_body | 24 | -3.179055e-03 | 2.741181e-07 | 1.091049e-11 → 8.714763e-12 |
| ed | solid_body | 48 | -7.964789e-04 | 1.832802e-08 | 1.344977e-13 → 1.050395e-13 |
| ed | solid_body | 96 | -1.992278e-04 | 1.178618e-09 | 1.968547e-15 → 1.553629e-15 |
| ed | degree_two | 24 | -1.114892e-02 | 9.943337e-07 | 2.632739e-08 → 2.638056e-08 |
| ed | degree_two | 48 | -2.799231e-03 | 6.325566e-08 | 1.667349e-09 → 1.668135e-09 |
| ed | degree_two | 96 | -7.005654e-04 | 3.981667e-09 | 1.045909e-10 → 1.046028e-10 |

Angular-momentum changes (candidate minus before), absolute components.
The degree-two field has zero analytic global angular momentum, so dividing
by its cancellation-dominated source total would be misleading.

| Grid | Field | C | Delta Lx/sigma | Delta Ly/sigma | Delta Lz/sigma |
|---|---|---:|---:|---:|---:|
| equiangular | solid_body | 24 | -2.488761e+04 | 3.982018e+05 | 3.009475e+16 |
| equiangular | solid_body | 48 | 2.488761e+04 | 1.182162e+05 | 1.898394e+15 |
| equiangular | solid_body | 96 | 1.244381e+04 | -4.028682e+05 | 1.188986e+14 |
| equiangular | degree_two | 24 | 0.000000e+00 | -1.244381e+04 | -4.013128e+05 |
| equiangular | degree_two | 48 | -1.151052e+05 | 0.000000e+00 | 1.588919e+06 |
| equiangular | degree_two | 96 | -8.014589e+05 | 1.866571e+04 | 3.185614e+06 |
| ed | solid_body | 24 | -1.244381e+04 | 0.000000e+00 | 9.101332e+15 |
| ed | solid_body | 48 | 0.000000e+00 | -6.221903e+03 | 6.037936e+14 |
| ed | solid_body | 96 | 6.221903e+03 | 3.110952e+03 | 3.875864e+13 |
| ed | degree_two | 24 | 3.982018e+05 | 0.000000e+00 | 8.119584e+05 |
| ed | degree_two | 48 | 2.799856e+04 | 1.866571e+04 | 1.788797e+04 |
| ed | degree_two | 96 | -1.599807e+06 | 3.110952e+03 | 3.499821e+03 |

These changes are not roundoff-identical. They cannot certify or diagnose a
timestep conservation defect: no layer masses, coupling fluxes or integration
are present. No production patch is authorized by these representation budgets.
Maximum baseline scalar-amplitude AD residual against dK/da=2K at a=1 is
`1.409758e-15`. This checks homogeneity, not full wind-space AD or JIT equivalence.

### Figure, review and unfinished work

Final figure: `issue2976_wind_lift.png` in the campaign folder. It shows both
grids and fields, error versus resolution, and representative C96 face-4
southwest 8x8-cell corner maps. Before/after maps share signed limits; after
is explicitly physical-three, an unshipped candidate. Full maps are in
`issue2976_maps.npz` and `issue2976_ed_maps.npz`. Failed initial artifacts
are retained under `issue2976_initial_*`. NPZ files lack embedded run stamps;
the artifact hashes recorded below pin the map files beside their JSONs.

Two independent Codex subagents reviewed source, protocol, corrected
instrument and both raw result sets. They found and dispositioned the weak
control and incoherent frame. Both agree that no candidate passes and no
production patch is justified. The model-specific Claude/GLM review/vote
route in CLAUDE.md was unavailable among connected tools and listed models;
no such reviews or external votes are claimed.

Final report-review findings were dispositioned: angular-momentum units
corrected to m^4/s per sigma; position residuals labelled componentwise;
FV3 halo-exchange citation corrected to 3621-3622; quoted wind changes
labelled interior; tolerance wording limited to existing production/tests;
and the status explicitly leaves the root cause unresolved.

- Step 3: no production port or new production regression tests; no claimed
  old-code-fails/new-code-passes physics fix. The instrument correction is
  non-vacuous: its SAME spherical gate rejects the actual original-frame
  control and accepts the coherent frame. Original tests are unchanged.
- Step 4: no dycore before/after run. There is no validated production change
  to compare, and the atmosphere does not call this lift. A short dycore run
  could not demonstrate a nonexistent atmosphere lift repair.
- No new binary Fortran oracle run, full-wind gradient/JIT certification,
  closed ocean budget or exclusive-cause conclusion. No existing production
  or test tolerance, default, production config or smooth physics was changed.
- No pushes, GitHub writes, other-worktree edits or git-config changes.
  Only this report and the diagnostic/plot script change in the repository.

### Remaining choices disclosed for vote

The two protocols above list the numerical choices and alternatives. Additional
implementation/report choices (no external vote or unanswered approval claimed):

- Continue after finding the live ocean caller versus an explicitly narrower
  atmosphere-only stop: continued under the literal global condition. Propose
  retirement of dead atmosphere plumbing only; retain the shared operator.
- NPAR=1/single task versus 14: one task offers no added parallelism. All node
  jobs were sequential, used the supplied 64-bit launcher and one-hour limit.
- One committed measurement/plot script versus separate validator/plotter:
  combined here, reusing existing helpers; no second production lift.
- Stable nearest-neighbour sort plus three-distinct-face check versus a new
  explicit connectivity table: stable sort, no tie perturbation/clipping/floor.
- Raw Cartesian energy plus separate radial leakage versus silently projecting
  it away: report both. Absolute AM vectors versus division by a zero total.
- Baseline scalar-amplitude gradient check versus full AD/JIT suite: limited
  check, explicitly scoped because no physics patch is shipped.
- Figure uses seven fixed Okabe-Ito colours in ARMS order: black #000000,
  orange #E69F00, sky blue #56B4E9, blue #0072B2, vermilion #D55E00,
  green #009E73, purple #CC79A7. Diverging maps: blue/white/vermilion.
  Alternative: a continuous non-Okabe-Ito map. The representative corner was
  fixed before the first run, rather than selected by argmax.
- Names use issue2976 prefixes, _ed for live geometry, _initial for failed
  controls; alternative: numbered run folders. Versioned report here versus
  scratch-only. The request gave no explicit report filename.
- Added instrument order bracket and adaptive arms are disclosed in the
  second protocol. No production acceptance tolerance was loosened. These
  detail choices remain for a later vote, per the current task's instruction.

UNVERIFIED: prognostic ocean impact; the polar-frame inconsistency in a live
gradient; full AD/JIT equivalence; closed mass/energy/momentum budgets of any
proposed correction; exclusive cause; Claude/GLM review. No fix is claimed.

## Final render receipt and artifact hashes

The figure-only render used commit `690b500b2e`, job `30214586`, on a
compute node. Numerical results remain the earlier producer SHA/job above.
Decisive lines in
`logs/i2976_plot.scripts_plot_plot_cube_wind_lift_audit.py::test_plot_cube_wind_lift_artifact.log`:

```text
WT /work/bb1596/b381103/diffESM/wt-i2976 690b500b2e
1 passed in 7.53s
EXIT 0 scripts/plot/plot_cube_wind_lift_audit.py::test_plot_cube_wind_lift_artifact
```

The final PNG is 2880 by 2560 pixels; visual inspection confirmed both grids,
both fields, shared signed map limits and the explicit unshipped-candidate
label. `git diff --name-only 0dec7d99dd5957239335729286b15db1a8c96cec`
is the mechanical scope gate: only the report and plot/diagnostic script
changed. It does not certify the underlying model's existing conservation.

All hashes below are SHA256 of artifacts in the campaign folder. They pin
NPZ content; the maps have no independent embedded provenance stamp.

| Artifact | SHA256 |
|---|---|
| issue2976_results.json | `d2e1e8c8886ad2309f33c2dffc78946e0e33328a049f0e8a81ccad38a3a2e210` |
| issue2976_ed_results.json | `5d1db7788e26ecb332b1abc2a018e1f8fe737f03bd20c788350ea15f70e709b0` |
| issue2976_maps.npz | `6dfdd5f978de98040dc2197e769d05e594a94f7131f59258d0750efac69ffefa` |
| issue2976_ed_maps.npz | `4dbce7e0d6d877559e5e2ad31a3158803034ed9e6ae36407683fdaf1deb2e999` |
| issue2976_wind_lift.png | `3e1d75f93038dfafeaaec5a70b645917d3bb8434595e187c50d566726d705f67` |
| issue2976_initial_results.json | `eff748e7156b43757e6822571b832496d12e9bced741a7b43c242028a310acee` |
| issue2976_initial_maps.npz | `ffd4080ac9870dc7e360aa13811fa59334b070cfa366b8341ede003bd5af0e09` |
| issue2976_initial_wind_lift.png | `e7278bd24090d664c731f46db6acaa5bc5e09377c953929dfe2af959837171ab` |
