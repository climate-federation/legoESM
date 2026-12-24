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

Precompute review amendments (still before numerical execution): a unit
Cartesian cell with `v=x,u=0` must give exactly unit circulation/area, and
the SAME assertion must reject half amplitude and reversed sign. Also
record spherical exact-control amplitude ratios and orders. Averaged
Cartesian winds can contain radial leakage: report that energy separately;
`ke` denotes raw Cartesian reconstruction energy, not a closed horizontal
energy budget. Require the nearest three centres to lie on three distinct
faces. These strengthen the instrument without changing any production test.
