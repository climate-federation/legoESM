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
stops on each grid. Why it stops earlier on some of them is in the next section.
Controls: 4 tests pass; a shifted index, an ignored threshold and the old plot
label each fail their test.

## Why the updraught stops where it does (2026-12-28)

**Answer.** The scheme itself does this, not the port: OpenIFS 8f6f722, compiled and run on the
same columns, gives the same type, base and top. Two different parcels decide. The trigger
(`cubasen.F90`) lifts a test parcel. The updraught (`cuascn.F90`) is a second parcel that keeps
less of its buoyancy, and its top is counted one layer lower:

| | Test parcel of the trigger | Updraught |
|---|---|---|
| Work of the buoyancy | all of it (:556) | one third, `ZFACBUO` (:648) |
| First layer above the base | buoyancy at the base counts | counts as zero (`ZBUO` is not set there) |
| Mixing per metre | 0.4 `ENTRORG` (qs/qs at the surface)^3 (:489) | `ENTRORG` (1.3 - RH) (qs/qs at the base)^3 (:686) |
| Condensate | half of it leaves at every level (:536) | leaves as rain forms |
| Heat of freezing | of the new condensate, counted twice (:540, :546) | of the water from below (:601) |
| Cloud top | first level without upward motion (:615) | last level with upward motion (:702) |

Both depth tests ask for 200 hPa (`cumastrn.F90:518` and :639).

### The issue's sounding

Exact switches. Pressure of the updraught's top in hPa and final type; the columns after "as
is" change the updraught by known factors and leave the trigger alone.

| Updraught | sigma L30 | sigma L32 | sigma L40 | sigma L60 | CAM L32 |
|---|---|---|---|---|---|
| *trigger: base to top* | 371 to 169 | 348 to 127 | 355 to 152 | 962 to 658 | 413 to 131 |
| as is | 169 deep | 158 shallow | 152 deep | 810 shallow | 298 shallow |
| mixing x 0.25 | 169 deep | 158 shallow | 152 deep | 625 deep | 253 shallow |
| mixing x 0.5 | 169 deep | 158 shallow | 152 deep | 726 deep | 253 shallow |
| mixing x 2 | 169 deep | 158 shallow | 177 shallow | 878 shallow | 298 shallow |
| no form drag | 169 deep | 158 shallow | 152 deep | 777 shallow | 298 shallow |
| less condensate carried (rain conversion x 10, threshold x 0.1) | 169 deep | 158 shallow | 152 deep | 794 shallow | 253 shallow |
| buoyancy at the base counted | 169 deep | 158 shallow | 152 deep | 810 shallow | 298 shallow |
| work of the buoyancy x 3 | 169 deep | 158 shallow | 177 shallow | 827 shallow | 298 shallow |
| ... and mixing x 0.01 | 169 deep | 158 shallow | 152 deep | 135 deep | 298 shallow |
| ... and buoyancy at the base counted | 169 deep | 158 shallow | 152 deep | 135 deep | 253 shallow |
| ... and less condensate carried | 169 deep | 158 shallow | 152 deep | 135 deep | 253 shallow |

As is, the updraught ends at the kinetic-energy test (`cuascn.F90:698`) on all five grids: what
mixing leaves of its energy does not carry it through the next, negatively buoyant layer. So do
the changed ones, except the three on sigma L60 that reach 135 hPa; those end at the -2 K limit
for overshoot. What brings the updraught to its end differs from grid to grid:

- **CAM L32, the deck's grid: a cloud without real buoyancy, and the heat of freezing in the
  trigger (CONFIRMED).** The cloud starts at 413 hPa, within about 0.2 K of neutral. The
  updraught has +0.12, -0.06 and -0.13 K at 351, 298 and 253 hPa; its energy, 1.2 m2 s-2, ends in
  the third layer. The test parcel has 0.23 K more buoyancy in the first layer, before the weight
  of its condensate: the heat of freezing of the 1.4 g/kg that condense there, counted twice
  (`cubasen.F90:540` and :546; the port copies this). The updraught freezes only water that comes
  from below (`cuascn.F90:601`). With the full work of the buoyancy the test parcel then coasts to
  131 hPa. With this heat counted once, or not at all, the parcel from 413 hPa is no longer deep;
  the trigger takes the parcel from 351 hPa instead, and that updraught ends at 155 hPa: a cloud
  of 196 hPa, still shallow. Nothing we changed in the updraught makes the column deep. Each change
  lifts the top by one layer at most, and so do the full work, next to no mixing, the buoyancy at
  the base and less condensate together.
- **Sigma L60: mixing (CONFIRMED).** The sounding is only about 1 K unstable. The updraught
  starts with +1.7 K at 946 hPa, loses 0.3 to 0.4 K in each of the next layers, is neutral at 861
  hPa and has used up its energy at 794 hPa. Half the mixing lifts the top by 84 hPa, a quarter by 186 hPa, twice
  the mixing lowers it by 68 hPa. The test parcel goes on to 658 hPa.
- **Sigma L32: only the way the top is counted (CONFIRMED).** Both parcels stop in the same layer,
  at the sounding's tropopause (150 hPa), and no change of the updraught moves it. The trigger
  counts that layer and the updraught does not; this one layer of 32 hPa puts 222 hPa above the
  limit and 190 hPa below it.
- **Sigma L30 and L40** are deep by 2.6 hPa, for a cloud that starts aloft (371 and 355 hPa). At
  L40 this hangs on one layer of overshoot.

OpenIFS on this sounding for every uniform grid from 20 to 140 levels: deep only at 25, 30, 39,
40 and 53 levels, always for a cloud that starts near 360 hPa and clears the limit by 2.6 to
10 hPa; from 57 levels up always shallow, from about 955 to 815 hPa. The sounding is not a deep
case for this scheme at the resolution it was made for. The weak heating of the shallow cases
(1 to 5 W m-2 with the deck's switches) is not a grid effect either: a shallow cloud is closed
on the heat and moisture supplied below its base, the test column supplies none, and the deck then
sets the mass flux to almost zero.

### Real columns

2,000 columns of the hourly ERA5 model-level analysis: 1,000 random points between 60S and 60N
at 12 UTC on 15 January and on 15 July 2020. Grids: their own 137 levels; every second, third
and fourth interface of these, counted from the surface (L69, L46, L35); CAM L32; CAM L32 with
every layer split in 2 or 4 by FV3's mean-preserving parabolic remap, which knows no more than
the 32 layer means. One call of 112.5 s with the deck's switches at 100 km grid length. No wind
and no tendencies of dynamics or radiation; the surface heat fluxes, spread over the lowest 60
hPa, stand in for those of the vertical diffusion. The heating is therefore that of one call, not
a climate.

| | CAM L32 | L35 | L46 | CAM L32 split in 2 | L69 | CAM L32 split in 4 | L137 |
|---|---|---|---|---|---|---|---|
| Levels | 32 | 35 | 46 | 64 | 69 | 128 | 137 |
| Deep at the trigger | 251 | 282 | 362 | 327 | 382 | 383 | 445 |
| ... lost at the second check | 106 | 134 | 201 | 169 | 213 | 209 | 256 |
| ... of these by one layer only | 60 | 87 | 83 | 40 | 51 | 12 | 21 |
| Final type deep / shallow / mid-level | 145 / 861 / 191 | 149 / 878 / 192 | 161 / 946 / 196 | 158 / 812 / 201 | 169 / 882 / 223 | 174 / 607 / 316 | 189 / 713 / 292 |
| Deep here and on L137 | 102 | 105 | 127 | 131 | 147 | 161 | - |
| Same type as on L137 (%) | 64 | 61 | 68 | 77 | 79 | 82 | - |
| Cloud top minus L137 where both are deep, median (hPa) | +58 | +63 | +39 | +21 | +19 | +6 | - |
| Mean heating (W m-2) | 118 | 112 | 116 | 86 | 111 | 55 | 72 |
| ... by deep / shallow columns | 30 / 87 | 29 / 81 | 30 / 85 | 28 / 56 | 30 / 80 | 25 / 28 | 28 / 43 |
| RMS heating difference from L137 (W m-2) | 385 | 373 | 293 | 232 | 338 | 121 | - |
| Rain (mm/day) | 1.37 | 1.36 | 1.34 | 1.03 | 1.36 | 0.64 | 0.84 |
| Deep with half the mixing | 189 | 230 | 286 | 263 | 319 | 312 | 362 |
| Time of the scheme (CAM L32 = 1) | 1 | 1 | 2 | 6 | 5 | 24 | 27 |

- The second depth check takes the label from 42 % (CAM L32) to 58 % (L137) of the columns the
  trigger calls deep; all of them stay convecting, as shallow. On CAM L32, 60 of these 106 miss
  the limit by the one layer that the two parcels count differently; on L137, 21 of 256.
- 248 of the 251 updraughts of these columns on CAM L32 end at the kinetic-energy test, and 97 %
  on all grids; the rest nearly all at the -2 K limit for overshoot.
- Mixing decides most. With half of it CAM L32 loses 68 columns instead of 106 and L137 83 instead
  of 256; with twice, 162 and 399. Carrying less condensate helps less (83 and 184). Three times
  the work of the buoyancy costs more columns the label (128 and 306), because it also brakes
  harder once the buoyancy is negative.
- Column by column the grid matters more than in the mean. CAM L32 finds 145 deep columns and L137
  189, but only 102 are the same. Of the 87 it misses, 49 are not deep at the trigger, 28 miss the
  limit by one layer and 10 by more.
- The smooth defaults and OpenIFS's exact switches give the same type in all but 2 of the 14,000
  cases. On these columns too the port and OpenIFS agree (all 2,000 on CAM L32, every eighth
  elsewhere): no type, base or top differs, tendencies and fluxes to 1.4e-11 of their maximum.

### Options

| | Effect | Price |
|---|---|---|
| Leave as is | 64 % of the columns have the type they have on L137 | none |
| Run the scheme on split layers and add its tendencies up again | in 2: 77 %, in 4: 82 %; the heating error falls by 40 and 69 % | 6 and 24 times the time of the scheme (the trigger's search grows with the square of the level count); a departure from the original |
| More model levels in the deck | L46: 68 %, L69: 79 %; the heating error falls by 24 and 12 % | 2 and 5 times the time of the scheme, and the whole model gets dearer |

No option is built or switched on here.

### Found on the way

The wrapper (`_ifs_faithful.py`) hands CUMASTRN the middle of each layer as its height. IFS hands
the pressure-weighted mean height (`gpgeo.F90`), the form `cam_fv_heights` already computes. On
CAM L32 this changes the type of 22 of the 2,000 columns and the mean heating by +1.5 W m-2; from
64 levels up, of at most 11. On the sounding it turns only sigma L40 from deep to shallow. It is
not repaired here: the stored reference columns and the recorded gaps of the smooth defaults are
tied to the present heights and must be measured again with it.

### Repeat

Batch CPU job, `JAX_ENABLE_X64=1`; `BUILD` holds `oracle.x` of
`scripts/validate/oracle/bechtold_ifs/build.sh`:

    P="python -m scripts.validate.ifs_updraught_top_2208"
    $P extract --out E1 --date 2020-07-15; $P extract --out E2 --date 2020-01-15
    $P levels --out OUT; $P openifs --out OUT --build BUILD --era5 E1 E2
    $P columns --out OUT --era5 E1 E2; $P cost --out OUT --era5 E1 E2; $P report --out OUT
    python scripts/plot/plot_ifs_ascent_vs_nlev.py --updraught-top OUT figure.png

Checks: in every layer the updraught passes, the kinetic energy rebuilt from the table equals the
port's to 1e-12 m2 s-2 (all 2,432 updraughts of the trigger-deep columns); 14 mutants of the probe
each fail its tests (`tests/validate/test_ifs_updraught_top_2208.py`).
