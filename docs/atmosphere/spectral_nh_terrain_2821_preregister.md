# Spectral NH terrain balance (#2821): preregistration

Baseline: `64980f68b5b9e0934cce801ef18dd51970995083`.
Read issue #2821 and merged PR #2928, including their measured residuals and
the MPAS hydrostatic-only slope approximation. No production defaults change.

## Proposed equations (before measurement)

Retain the existing one-dimensional reference and J-weighted spectral state.
Use the shared `compute_base_state_3d` to construct a physical-height resting
atmosphere, encoded as theta-theta0 and J(rho-rho0). This avoids changing the
state/checkpoint meaning and the existing uniform-tracer representation.

With upward-positive z, zstar and w, z = h + J zstar, s = grad_star z:

    a_h = -cp theta grad_star pi'
          + s [cp theta/J d_star pi' - g theta/(J theta0)]
    a_w = -cp theta/J d_star pi'
          + g theta'/(J theta0) + g(1/J - 1)
    Omega = w - u.dot(s)

The reference-pressure metric terms above are necessary because the retained
reference depends on zstar, not physical z. The full slope derivative retains
the nonhydrostatic part omitted by MPAS's hydrostatic approximation. All
vertical transport uses Omega; closed boundaries have Omega = 0 and physical
ground w = u.dot(grad h). The flat branch retains its original arithmetic.
The existing implicit operator remains column-local; terrain projection is
held during each acoustic stage, like the stage horizontal velocity.

## Measurements and decisions

Before/after use identical physical initial fields and resolved configuration:
T21 and T42, L30, H=30 km, Gaussian hill centred at (0, pi), 2000 km half-width,
heights 1 and 2 km, projected to the existing 0.667 band; dt=6 s, 150 steps
(900 s), 20 acoustic substeps, Earth radius/rotation, dry, no physics, sponge,
hyperdiffusion or mass/energy fixer. Both acoustic modes are checked.
Before any run started, independent review required the moving fixture to
start with the SAME representable kinematic ground w in both arms. Without
that control the comparison would include a boundary-condition repair.

Primary resting profile: constant theta=300 K (the existing default reference,
so hydrostatic quadrature is exact). Additional isothermal 250 K profile
checks a nonconstant theta and finite vertical-difference residuals.
Report max absolute physical horizontal velocity, relative dry-mass change,
and FULL total-energy change (EOS Exner, physical height, horizontal and
vertical KE). Also check a moving nonhydrostatic perturbation so rest cannot
make the energy check vacuous.

Confirm: after-fix resting speed <0.1 m/s (existing MPAS terrain-rest bar),
dry-mass relative drift <1e-13 (existing spectral tracer-mass bar), total-energy
absolute relative drift no larger than baseline, allowing only fp64 reduction
round-off (1e-13). Refute any fix failing these; do not loosen these bounds.
Flat control compares every output array byte-for-byte against archived
baseline code on a nonzero state; a planted output perturbation must be
rejected. Gradient: a one-step directional derivative versus central finite
difference, existing gradient-check scale rtol=1e-5, atol=1e-8. Every added
behavioral test must be run without its fix; preservation controls use planted
violations because by definition reverting a preservation fix cannot fail.

Choices and alternatives will be recorded in the final report, including any
post-hoc changes. Two independent design readers found no transform-space
obstruction, but neither energy closure nor runtime performance is assumed.

## Round 2 before measurement (2026-12-24)

Whole-node node.sbatch replaces the withdrawn CPU/memory cap. Retain all
registered configurations and thresholds. Run each baseline/candidate pair
sequentially within one parametrized case, cases in parallel, and compare
all represented initial arrays byte for byte. Per-case JSON avoids races.
Also record initial/final absolute axial angular momentum using the existing
NH diagnostic adapted to Gaussian geometry and J*rho. Integrate the mountain
pressure torque -integral(p_surface*d_lambda h dA) by the trapezoid rule at
every 6-second step, with shared MPAS-A ground pressure extrapolation. Report
the remaining residual explicitly; this diagnostic boundary quadrature is
not a proven discrete invariant. Retain the registered cell-centred KE based
on mean interface w, disclose its distinction from mean interface KE.
Protocols already exist in docs/atmosphere (fv3_nh_consv_te_preregistration.md,
cloud_cover_arms_prereg_2026-09.md); retain this one there under user's exception.

## Reproduction

The executed paired harness is preserved as
`tests/atmosphere/nonhydrostatic/validation/spectral_nh_terrain_2821_probe.py`.
Its five measurement/control functions are AST-identical to the report-folder
harness used in the initial round-2 jobs. Run named selectors with node.sbatch;
the `test_before` selector deliberately fails on the broken baseline.
Prepare the archived baseline from its git blob (no other checkout required):

```sh
git show 64980f68b5:packages/atmosphere/legoesm/atmosphere/dynamics/gcm/spectral_nh.py > /scratch/b/b381103/issue_logs/campaign_2026-12-24/i2821/spectral_nh_baseline.py
```

The 24 parametrized `test_measure_pair` selectors reproduce all paired
measurements. `test_energy_nonregression` reads those 24 pair files and repeats
the unchanged mass/energy gates; `test_flat_bitwise` compares all seven state
fields; `test_gradient_evidence` records the AD/FD values for both modes.
The report contains task manifests and source hashes. The final diagnostic
uses canonical Exner helpers; inverse exponent byte identity and a compute-node
pressure byte-equality control certify equivalence to the running expression.
