# Issue 2976: wind-lift audit

Status: static caller audit complete; numerical investigation pending.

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

Pending.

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
| Input exchange | `:3618-3619`, geographic A-grid scalar halo exchange | `grids/halo.py:1235-1244,1299-1315`, local to geographic, scalar halo, back to local at each padded position |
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
