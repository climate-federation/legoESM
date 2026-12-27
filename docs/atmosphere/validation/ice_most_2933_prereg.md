# B2 sea-ice MOST candidate: preregistration

Owner-approved direction: campaign ballot B2 option 3, unanimous; develop and
validate stability-aware ice exchange before deciding a production default.
The candidate is not yet a recommendation or an observed-flux fidelity claim.

Reuse: core fixed-roughness MOST and grachev2007_sheba (Grachev et al. 2007,
doi:10.1007/s10546-007-9177-6), Businger-Dyer unstable branch. Ice momentum
roughness = existing SeaIceConfig default 5e-4 m, scalar/momentum ratio inherited
from the resolved surface config; gustiness off. Ice-specific saturation and
L_s(T) from shared thermo; heat/water retain their equal exchanged values.
The existing MOST smooth zeta cap and iteration count remain as configured.
This is a candidate composition of existing algorithms, not a new oracle port.

## Numbers and confirmation/refutation before running the probe

1. Synthetic MPAS bridge: retain the existing 42-cell 260 K / 1.5 g/kg / 8 m/s
   protocol and ice skins 240--271 K. Report per-ice-area sensible and latent
   flux for ocean, tiled-constant, and ice_most. Check finite fluxes and
   nonidentical stability response vs the constant law. No absolute realistic
   flux threshold is inferred from this artificial inversion.
2. Exchange tests: per-cell heat/water residuals must meet the existing fp64
   tolerance 1e-12 times the absolute atmospheric flux scale. Compare the
   exported ice flux to an independently invoked core MOST solver with the
   prescribed ice humidity/roughness and L_s charge. Nonzero stress must carry
   exactly the ice/water covers. Failure refutes wiring/closure.
3. Differentiability: existing check_grads tolerance 1e-5, finite nonzero
   reverse derivative, eager/JIT parity at 1e-12. Failure refutes AD readiness.
4. Real-state sensitivity: use day-30 checkpoint from
   /work/bb1596/b309178/diffESM/amip_cam6bias_2026-11/
   s19_split_vt_06ee6922b9_1yr and its recorded forcing/configuration.
   Report all finite ice-covered ocean cells, no QC deletion. Fluxes and
   area-weighted means must be finite. Any nonfinite supported cell refutes
   numerical readiness. This is a saved-model-state evaluation, not an
   observed-exchange score. Missing forcing/metadata blocks that claim.
5. Revert controls: independently remove candidate dispatch, replace ice
   humidity by liquid, or charge/invert with the wrong latent heat. Each
   associated new assertion must fail. Restore after each mutation.

Acceptance does not demonstrate realistic exchange. An observed sea-ice
exchange dataset and agreement protocol are still required before adopting
this candidate in production. No production config is changed by B2 option 3.

Detail picks are recorded in the unit log choices.md for Claude/GLM review.

## Results after the preregistered run

Implementation `2a2840f376`; main baseline
`9d3f5f8039e326289b2db97202524d1ab51615e5`. All runs used SLURM account bb1596,
gpu partition, one requested GPU, four CPUs, JAX_PLATFORMS=cpu and x64.
Artifacts live in the campaign's `i2933` log directory. The plotted source
patch SHA256 is
`5d78f80eef1267c20f38ecfd982648807d8052a0f38c82893a3e462af793e987`,
which is exactly `git diff ac1f6a64d5 2a2840f376 | sha256sum`.

- Across the six independent core-law/bridge fixtures, the maximum boundary
  heat residual was 1.1368683772161603e-13 W/m², water residual
  4.0657581468206416e-20 kg/m²/s, and normalized residual
  3.7091567265556284e-16. Solver-mass water/momentum budgets, reverse gradient
  checks and eager/JIT parity passed. These are exchange-boundary checks.
- POST-HOC physical-inventory diagnostics reached 2.1955093992831465e-18
  kg/m²/s water and 2.6479938242118806e-9 W/m² enthalpy residual. These
  diagnostics do not distinguish subtraction round-off from redistribution;
  they do not establish general energy conservation. The reused theta
  diffusion helper explicitly disclaims enthalpy conservation. No change to
  its numerics or acceptance thresholds is part of this candidate.
- Synthetic 20 K inversion: sensible heat (ocean / tiled / candidate) was
  -8.20757479 / -288.81714654 / -40.57348806 W/m² of ice. The candidate's
  latent heat was -6.18360919 W/m². See `ice_candidate_synthetic.{png,npz,json}`.
- Day-30 saved-state evaluation retained all 5,563 positive ice-area cells.
  Ice-area-weighted candidate sensible/latent heat was
  -15.92462586282388 / -1.0291579512890807 W/m², with no supported nonfinite
  flux. The ocean-law values were -6.591802703201729 / 0.6852389336443172;
  the tiled-law values were -59.03496956255006 / -2.438798486105648.
  See `ice_candidate_checkpoint.{png,npz,json}` for arrays and input hashes.
  This uses saved state plus recorded forcing and current production-resolved
  turbulence; it is not a replay of every setting of the historical run.
- Integration/CLI/tile tests: 592 passed, 2 skipped, 3 failed. Required
  ratchets: 614 passed, 1 failed. Plot and existing psi-oracle tests: 18 passed.
  Sea-ice module: 16 passed. The baseline reproduced exactly the same four
  failure IDs (4 failed, 1191 passed, 2 skipped); these remain with the main CI
  repair unit. Ruff F821 is clean; all three F401 findings also exist on main.
- Four targeted mutations (dispatch, liquid humidity, wrong heat charge, wrong
  mass inverse) each produced six assertion failures, then were restored.

This completes a candidate composition and numerical/saved-state evaluation,
not an observed-exchange accuracy assessment. Roughness calibration, a
converged-flux assessment and an observed ice-exchange protocol remain open.
Production adoption awaits that validation and the scheduled Claude/GLM review.
Detail picks and their pending votes are in the unit log's `choices.md`.

The whole-fix revert control requires all twelve new JUnit cases to fail, not
merely a nonzero pytest exit. It exposed a resolver case that accepted a
forwarded string without validating the public config. The test now invokes
`validate_strict` first. The strengthened control produced **12 failed** and
no passes/errors/skips; after restoration **17 targeted cases passed**.
No physics computation changed during this test strengthening.
