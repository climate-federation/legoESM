# B60 light-convention check — pre-registration (2026-12-18)

Research only. No tuning or physics/default changes. Existing faithful oracle
and shared leaf kernel are reused. Independent laws are transcribed in
`test_light_convention_matched_leaf` in the faithful test module.

Fixed synthetic single-leaf panel: T=15/25/35 C, VPD=1000 Pa, CO2=400 ppm,
pressure=101325 Pa, PPFD=200/800/1600 umol m-2 leaf s-1. Compare gross carbon
assimilation before respiration, on identical leaf area and numerical PPFD.
Normalize capacities back through the host's own temperature responses.
This isolates the photon coefficient and electron-transport equations; it is
not a ground-area canopy or field-skill comparison. No time window or samples
from the held-out EC panel are used.

Numbers: (a) host low-light carbon slope / rpmodel phi0(T), (b) host gross
assimilation / rpmodel wang17 gross assimilation at the matched optimum.
Both must be finite and positive; report every case. The capacity oracle must
match Vcmax and Jmax at relative 1e-9, the existing faithful-test tolerance.

CONFIRM a universal missing factor of two in optimal capacities only if the
capacity-oracle ratios are 0.5 or 2 at every case (within rel=1e-9).
REFUTE that narrow hypothesis if both capacity ratios are 1 at every case.
A host/rpmodel gross-rate discrepancy alone does not establish a photon-unit
bug: the host also differs in electron-transport curvature and co-limitation.
A temperature-dependent low-light slope ratio refutes an exact universal
factor of two in that coefficient. These conditions do not establish which
model's conventions explain any observed EC-site bias.

Controls: independently computed host gross rate matches the real kernel at
rel=1e-9; half the photon input must fail that equality. Reverting the card to
generic values must fail its routing test. No conserved mass, energy or
momentum inventory is advanced by this parameter-only diagnostic.

Source: rpmodel commit 083f1ebd999775a797b55fd954d312f1b593db1d,
R/rpmodel.R:404-439 (fapar*ppfd, Vcmax, Jmax, gross Ac/Aj).
