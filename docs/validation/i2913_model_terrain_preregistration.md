# B11: static terrain comparison, preregistered before execution

Production remains unchanged. No drag retuning or prognostic integration.
Extend the existing #1712 plotter, with the established pinned level-5 mesh,
ETOPO2022 0.25-degree fine terrain and 3.5dx top-hat comparator. Invoke the
canonical file-based MPAS terrain loader with the production terrain source,
land-mask source (or explicitly empty) and smoothing count; record resolved
inputs and hashes. If these cannot be identified, report blocked rather than
calling a surrogate actual production terrain.

Number: area-weighted land mean of top-hat residual MSE minus MSE about actual
model terrain [m²]. Land population stays mean(max(z,0)) > 0, as in the
original comparison. Also retain established band ratios and mean RMS [m].
Positive difference CONFIRMS the top-hat candidate adds more mean-offset relief
than the actual model terrain; zero/negative REFUTES that directional claim.
Neither outcome establishes climate skill or authorizes adoption.

RMS² = footprint central variance + (fine mean - model height)². Since the
model height is constant within a cell, central Var(fine - model) is exactly
the footprint variance. Report RMS as RMS, never call the added bias variance.
The control compares moment-based RMS with direct area-weighted fine-point
squared residuals. Archive, non-finite, overwrite, and single-centre query
controls must fail when their respective fixes are reverted.

Budget: offline NumPy diagnostics; no prognostic mass, energy or momentum
is advanced. Production configuration and all physics coefficients unchanged.
