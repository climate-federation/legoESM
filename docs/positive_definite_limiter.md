# Positive-definite flux limiter (shared, all dycores)

`legoesm.core.positive_definite` is a grid-agnostic port of ICON's
positive-definite flux limiter (`vflx_limiter_pd`, `mo_advection_vlimit.f90`,
`itype_vlimit = 3`; horizontally icon4py
`compute/apply_positive_definite_horizontal_multiplicative_flux_factor`,
`itype_hlimit = 4`; Zalesak 1979).  Every OUTGOING flux of a cell is
multiplied by

    r = min(1, q m / (dt * outflow + dbl_eps)),   dbl_eps = float64 eps

so a cell never exports more tracer than it holds.  Only fluxes are rescaled
(what one cell loses its neighbour gains): tracer mass is conserved exactly,
nothing is clipped, no fixer.  Where nothing overdraws, `r == 1` exactly and
the fluxes come back bitwise.

## Switch

Opt-in, default OFF in every dycore, so default runs are unchanged.  One name
for all dycores: `positive_definite_limiter: bool` in the dycore's tracer
config.  Consumer today: ICON-NH vertical PPM (`ICONTracerConfig`).  Wiring
the other dycores is a follow-up.

## API

```python
from legoesm.core import positive_definite as pd

# column / vertical: q m per layer (..., nlev), level 0 at the top;
# upward-positive tracer mass flux at half levels (..., nlev+1),
# index k = top of layer k, so layer k gains dt * (F[k+1] - F[k])
F_lim = pd.limit_column_fluxes(q * m, F, dt, dtype=jnp.float64)

# any horizontal grid (structured flattened or unstructured): flux (nFaces, ...)
# positive from cell donor_pos[f] to donor_neg[f] (ghost index >= nCells for
# a boundary side); weight_* turn a face flux into donor tracer-mass units
# (e.g. edge length / cell area)
F_lim = pd.limit_face_fluxes(q * m, F, donor_pos, donor_neg, dt,
                             weight_pos=w_a, weight_neg=w_b)

r = pd.flux_factor(q * m, outflow)               # the per-cell factor only
```

- `dtype` is the working precision (e.g. float64 for float32 storage); the
  limited flux is RETURNED IN IT.  Do the flux divergence and the tracer update
  in that dtype and cast q to storage once: casting the limited flux back to
  float32 can overdraw the donor again (codex r13: -2.2e-8).  A working dtype
  in which `dbl_eps` underflows (float16) is refused.
- Weights: with cell areas `A`, edge length `l`, `w_a = l / A[donor_pos]` and
  `w_b = l / A[donor_neg]`.  The area-weighted tracer total is then conserved,
  and only ghost faces change it.  A ghost-donated flux (inflow from outside)
  is not limited.
- Apply it to the final tracer fluxes of the step, before the flux divergence.

## Differentiability (RULE 5 known difference)

ICON's exact `min(1, .)` with no smoothing band (user decision 2026-12-13).
Codex r13 showed why: a smoothed min also shrinks r for cells that do not
overdraw, and in a nearly drained layer that left q = 3.4e7.  The gradient is
piecewise: it has a kink where r reaches 1.  Its one-sided derivatives with
respect to the tracer mass are `F / (outflow + eps)` on the r < 1 side and 0
on the other (tested).  There are no width parameters.  Other kinks are kept
exact, because the flux is continuous through them: `max(0, F)` in the
outflow and donor selection by the flux sign (both at F = 0).

## Known differences / limits

- ICON limits interior half levels only, because its top and bottom fluxes are
  zero.  Here boundary faces are limited too, which is identical for zero
  boundary fluxes.
- Shared with ICON: the factor compares a cell's outflow with its CONTENT and
  ignores same-step inflow.  In a multi-cell sweep (|Courant| > 1) it therefore
  throttles a uniform tracer (ICON-NH r8 column: q = 1 -> 0.643).  This is why
  it is off by default.
- Positivity holds in exact arithmetic.  The leftover `q m - r * outflow` is
  still a rounded difference, but its exact value is
  `q m * dbl_eps / (outflow + dbl_eps) >= 0`.  Every counterexample tested
  stays >= 0 (`tests/core/unit/test_positive_definite.py`,
  `tests/atmosphere/nonhydrostatic/unit/test_icon_nh_tracers.py`).
- ICON's horizontal Miura PD limiter keeps its own smoothed factor (`limiter_width`,
  recorded in docs/icon_nh.md), so its default runs stay bitwise.  The vertical
  limiter and this module use the exact min.
