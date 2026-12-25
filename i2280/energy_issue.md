# KF-Eta: inherited host-energy non-conservation needs a conservative feedback
Nine warm-rain fixture arms, all 15 columns, hard and smooth-default widths:
maximum |sum(m*(cp*dT+Lv*dqv))| is 2422.030210102 / 2441.528904155 W/m2.
The largest deficit is trigger-1 arm L_nat_w05_t1, zero-based column 10.
These are instantaneous rates over TIMEC=1800 s, applied with model dt=300 s;
the native trigger-3 arm gives -1780.981007941 / -1789.921914914 W/m2.
At the worst default column: Lv*rain=12070.6883, heating=10384.4777,
gross absolute heating+vapour=38546.2447 W/m2 (residual is -20.23%, -23.51%, -6.33%).

Actual default operator split at that same column, W/m2:
updraft exchange -58628.023611; downdraft exchange +3319.337903;
subsidence work +51886.274065; theta-vs-DSE/work discrepancy +1091.594109;
humidity Exner -26.845203; feedback melting -83.869252 + moist-cp correction 0.003085.
Other terms are roundoff there. Plume latent/moist-cp effects and downdraft
internal evaporation/melting are not individually resolved by this operator split.
Hard residual matches compiled WRF output; wrapper adds at most 3.64e-12 W/m2
on its five checked arms. The unchanged specific-humidity/mixing-ratio seam needs review.
No current production user selects this opt-in path; the smooth surrogate stays default.
An explicit non-production WRF comparison deck exists. Water remains roundoff-conserving.

Two closure options (both change WRF temperature tendencies and lose exact agreement):
1. Transport and exchange one host-consistent moist enthalpy, with consistent
   latent heat, heat capacity, phase feedback and mechanical work throughout.
2. Project final column heating onto zero host-energy residual while retaining
   every water tendency; this closes the budget but changes the heating profile.
