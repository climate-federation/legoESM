# Cube salt-fixer target (B33 / #2804)

## Contract and source audit

The conserved model inventory is `I_S = sum(area * wet * h * S)` [PSU m3],
using `compute_layer_thickness` and the fixer's existing geometry/mask convention.
Real salt mass is `rho_0 * I_S / 1000` only for the real-salt channel; virtual
freshwater deliberately changes `I_S` without adding water volume. This is the
existing Boussinesq cube formulation, not a real-freshwater free-surface scheme.
No NEMO operator or fidelity gate is changed.

Executing cube sources:

- `physics/surface_forcing/external.py:188-195`: freshwater positive into the
  ocean gives `dS_top = -S_top * fw / (rho_0 * h_top)`; real salt adds
  `1000 * salt_flux / (rho_0 * h_top)`. There is no freshwater eta source.
- `physics/surface_forcing/prescribed.py:155-163`: positive E-P salinifies via
  `S_top * E_minus_P / (dz_ref[0] * J)` (m/s, opposite sign to external fw).
- `physics/surface_forcing/restoring.py:152-170`: SSS relaxation is an external
  salt source/sink, `(S_target-S_top)/tau_S`.
- `physics/surface_forcing/integration.py`: combined adds prescribed + restoring;
  flux_feedback supplies its own SSS relaxation/piston and ice mask;
  bulk_formulas supplies zero salt. Disabled/absent surface physics supplies zero.
- `physics/combined.py`: surface_only retains surface forcing + shortwave only;
  shortwave contributes heat but zero salt. Interior mixing/transport is excluded.
- `dynamics/ocean_model.py`: eta is held fixed across baroclinic stages. Euler
  uses weight 1; SSP-RK3 uses 1/6, 1/6, 2/3 at entry, s1, s2. Barotropic changes
  geometry afterwards; the fixer measures the final inventory on its corrected
  geometry, targeting the old inventory plus external exchange only.

Hence `expected_dSalt = dt * sum_stages(w * sum(area * wet * h_old *
 dS_surface(stage)))`. Reuse the existing heat quadrature and shared fixer core;
never infer salt exchange from heat or retain the whole baroclinic salt drift.
Defaults and production configurations remain as selected by their callers.
Whenever the existing conservation/salt fixer is enabled, it uses this target.

## Preregistration (before tests; synthetic, not a climate measurement)

Run only through the brief's CPU-on-GPU SLURM allocation, x64 + fp64 policy.

1. Moving C8 ocean, Euler and RK3, 1800 s, existing heat fixture extended with
   nonuniform S and real salt flux: final heat/salt gains equal their independently
   integrated external fluxes. Confirm if each error is <1e-6 of the nonzero
   exchange AND salt error <=32 eps64 of initial salt; refute otherwise. A
   zero-salt-target control must fail, as must a whole-baroclinic-gain target.
2. Uniform all-wet column (cube geometry), no transport or mixing: signed
   external freshwater plus real salt, prescribed E-P, restoring, combined,
   flux_feedback. Use dt*a=+/-0.1 for freshwater and dt/tau=0.1 for restoring;
   exact affine-source Euler/RK3 polynomial is the independent expected change.
   Same closure bounds. Also require finite, matching nonzero JVP through the
   external salt-flux amplitude. Zero target must fail every new case; wrong
   first-stage-only RK3 target must fail the stage-dependent cases.
3. Run touched-module tests, cube/driver coupling tests and the five specified
   CI ratchets. Reproduce unrelated failures on pinned origin/main rather than
   altering unrelated code. Lint every touched Python file for F821/F401.

Detail picks are recorded in the external choices.md for later Claude + GLM
review, as required by the unit brief. All results remain UNREVIEWED until then.
