# Round 3 energy measurement registration

Reuse all warm-rain fixture arms, columns, dt, constants and hard/previous/default
widths from round 2. Host residual is sum(m*(cp*dT+Lv*dqv)); outward liquid rain
has zero reference enthalpy. Record residual, Lv*rain, signed column heating,
gross absolute terms and each signed ratio (undefined zero denominator = null).
Capture the *selected closure iteration's* actual theta/vapour sources, using
read-only test instrumentation. Split fixed updraft and downdraft exchange,
accumulated subsidence transport, humidity-dependent Exner conversion, moisture
borrowing and final melting. Separate actual final-melting moist-cp correction.
Any unresolved plume thermodynamics remain explicitly unresolved, not assigned
by a counterfactual change of constants. Sum must match the host residual at
roundoff on its gross-term scale. Reference fixture residual must reproduce the
hard-port residual at the existing 1e-10 oracle accuracy.
A prescribed two-layer subsidence flux, no condensation, must reproduce analytic
Exner-weighted heating and conserve its transported scalar; planted sign/heat
errors must fail. Regression bank uses signed per-column values, rtol=1e-6,
atol=1e-9 W/m2; positive and negative changes of a nonzero bank value must fail.
No physics, default or production selection changes. No GitHub activity.
