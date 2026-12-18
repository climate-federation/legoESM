# #2208 bounded cloud-depth diagnostic — preregistration

Scope: B63 option 1, diagnostic only. No production/default/physics changes.
Baseline protocol registered before running on 2026-12-18: use existing deep
fixture `_deep_column` at L30/32/40/60, and existing `_cam_l32_column` separately.
Keep fixture construction/rounding, kwargs, flux sign (-20/-100 W m-2 upward
convention), dt=112.5 s, and full `bechtold_convection` faithful smooth host
configuration. Explicit fp64 policy + x64; fixture rounding is retained.

Export CUBASEN trigger base/top, actual CUASCN entry type/active, CUASCN exit
base/top/type/active, final base/top/type/active, pressures [Pa], depth [Pa],
threshold [Pa], and each >= comparison. Fortran indices map to half pressure
array index k-1. Compare these with PMFU>0 extent, which is not cloud depth.

Source checked before hypothesis: OpenIFS commit
8f6f722f732b92fed2c39af763d8fcd1ab15f573,
`ifs-source/arpifs/phys_ec/cumastrn.F90:513-520` initializes type from
PAPH(KCBOT)-PAPH(ICTOP0); :634-640 reclassifies active types 1/2 from
PAPH(KCBOT)-PAPH(KCTOP). Both execute unconditionally after their preceding
calls in the port's deterministic default path. No assumption that the first
and final top, or mass-flux extent, are equal.

The prior elevated-base explanation is CONFIRMED only if L32's classification
stage has depth < RDEPTHS=20000 Pa with an elevated base, and the final type is
2. REFUTED if depth >=20000 Pa or the base is near the surface; a high mass-flux
top alone does not confirm anything. Compare both initial and post-ascent tests
to locate the binding stage. A controlled perturbation will be preregistered
following baseline inspection, before executing the perturbation. No heating
sum, skill, transport, or resolution-convergence inference is in scope.

Controls required: known synthetic pressure/index case; full-output observational
parity to uninstrumented wrapper; a planted index/pressure error must fail the
unit test; CLI driver executes all cases and exports strict finite JSON.
Budget: no prognostic/flux changes by observation; baseline arrays must agree
with uninstrumented call to oracle test tolerance. Counterfactual outputs are
not a production budget or proposed physics change.
