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

## Controlled perturbation — registered after baseline, before its run

Baseline artifact: D/depth_baseline/cloud_depth.json, probe SHA 4397f0e283 +
recorded source hash. At CAM L32 the trigger depth is 28206.857860088418 Pa
(type 1); CUASCN retains base=20 but moves top=13 to 18, yielding
11553.104615211516 Pa before reclassification (type 1 at ascent exit).
Final type is 2. At sigma L32 initial depth=22159.375 Pa and post-ascent
depth=18993.75 Pa; the top moves 5 to 6 at unchanged base=12.
These observations identify the post-ascent depth comparison as the binding
condition, rather than a shallow CUBASEN departure.

One controlled counterfactual on CAM L32: in the diagnostic process only,
change master RDEPTHS from 20000 to 10000 Pa. CUBASEN and CUASCN retain their
own 20000 Pa constants and all inputs/host config stay identical. The initial
master comparison still passes; only the post-ascent comparison changes value.
CONFIRM if trigger type, ascent-entry active/type, ascent-exit base/top/type
remain identical and final/wrapper type changes 2 -> 1. REFUTE if those upstream
values change, final type stays 2, or input/config hashes differ. This is a
causal diagnosis of classification only, not a proposal to change the split
or an explanation of all grid-dependent parcel evolution.

## Baseline measurements

D = `/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2208`.
SLURM compute job 29867810, `D/depth_baseline/cloud_depth.json` (source hash
stamped there), full faithful smooth host wrapper, one synthetic column per
case. All indices below are 1-based half levels. Pressures/depths are hPa.

| Grid | Initial base → top indices | Initial depth | After ascent base → top indices | Actual base → top pressure | After ascent depth | Entry → exit → final KTYPE |
|---|---|---:|---|---|---:|---|
| Sigma L30 | 12 → 6 | 202.599980 | 12 → 6 | 371.433320 → 168.833340 | 202.599980 | 1 → 1 → 1 |
| Sigma L32 | 12 → 5 | 221.593750 | 12 → 6 | 348.218750 → 158.281250 | 189.937500 | 1 → 1 → 2 |
| Sigma L40 | 15 → 7 | 202.600000 | 15 → 7 | 354.550000 → 151.950000 | 202.600000 | 1 → 1 → 1 |
| Sigma L60 | 58 → 40 | 303.900000 | 58 → 49 | 962.350000 → 810.400000 | 151.950000 | 1 → 1 → 2 |
| CAM hybrid L32 | 20 → 13 | 282.068579 | 20 → 18 | 413.469849 → 297.938803 | 115.531046 | 1 → 1 → 2 |

Binding condition at all three flipped grids (sigma L32, sigma L60, CAM L32): active KTYPE=1 after CUASCN with
PAPH(KCBOT)-PAPH(KCTOP) < 20000 Pa, so the first reclassification changes it
to 2. CUBASEN initially returned deep. Elevated cloud bases are confirmed;
PMFU extends below them through sub-cloud bookkeeping, so its lowest nonzero
level was never a measurement of KCBOT. This does not explain why CUASCN's top
moves differently across grids and does not establish convergence or realism.
The fixture constructs a grid-dependent moist adiabat (and sigma fixture rounds
to float32 before promotion); this is the existing test recipe, not an identical
continuous sounding resampled across grids. CAM geometry uses explicit fp64
policy here, so small geometry rounding differences from older no-policy probes
are expected and no exact comparison with their numbers is claimed.

Observation-only budget control: job 29868422, `D/unit.log`, all returned host
physics-output arrays on sigma L32 agree with the uninstrumented call; maximum
absolute difference = 0. No production source/config/default was edited.

Controlled configuration difference (all other constructor inputs/config fields
must remain identical, as checked by the counterfactual test):

| Field that differs | CAM L32 baseline | CAM L32 diagnostic counterfactual |
|---|---:|---:|
| Master RDEPTHS [Pa] | 20000 | 10000 |

CUBASEN/CUASCN module RDEPTHS remains 20000 Pa in both calls. No production
setting is proposed by this counterfactual.

## Counterfactual result

SLURM compute job 29868866, `D/depth_final/cloud_depth.json` (2026-12-19).
The baseline table is reproduced. On CAM L32 the 10000 Pa split leaves the
trigger, ascent entry and ascent exit unchanged and the final type becomes 1
instead of 2: CONFIRMED by the criterion registered above.

| Grid | Depth after ascent [hPa] | Final type |
|---|---:|---|
| Sigma L30 | 202.6 | deep |
| Sigma L40 | 202.6 | deep |
| Sigma L32 | 189.9 | shallow |
| Sigma L60 | 151.9 | shallow |
| CAM L32 | 115.5 | shallow |

The split at 200 hPa separates the two groups exactly, and the two deep cases
clear it by only 2.6 hPa. The label is therefore set by where the updraught
stops on each grid. Not explained: why the updraught stops earlier there.
Controls: 4 tests pass; a shifted index, an ignored threshold and the old plot
label each fail their test.
