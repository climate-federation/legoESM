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
