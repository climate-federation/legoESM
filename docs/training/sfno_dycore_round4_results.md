# SFNO round 4 — CPU launch-gate candidate; GPU launch remains blocked

Scope: owner round-4 instruction; branch `review/sfno-handoff-20261215`.
Protocol registered at559d57990c before jobs. Base8ad0e3c477.
Independent Claude + GLM review is PENDING. No reviewer execution, notifications,
push, PR, GPU pilot, target-pair generation/remap, training or benchmark.
The round-3 medium specification is unchanged. ERA5-only CPU ingestion tests
are distinct from generating dycore training pairs.

## Source and arbitrary-date ingestion

CONFIRMED on a SLURM CPU worker: invariant source resolves to
`/work/bk1099/data/E5/sf/an/IV/129/E5sf00_IV_2000-01-01_129.grb`,1627628 bytes,
SHA256`8e6323c537128345560d24662dc936a30df4ff9e23d47f4792a8f894b07bcd0b`.
Full bytes hash before/after agrees; CDO identifies129 and actually reads the
field through fldmean. No replacement downloaded. Exact receipts under
`/scratch/b/b381103/duo_era5_pairs/handoff/round4/`.

Pilot selection follows the reviewed round-3 spec:16 base parents, four per
season, each season spanning four training-year and UTC-hour quartiles; four
shifted variants, one per season, -4/-2/+2/+4 K in chronological parent order.
`pilot_dates.json/.csv` pin the exact20 outputs and parent-manifest identity.
All112 requested pilot source files have the exact requested timestamp and
37 pressure levels for PL fields in CDO metadata. Actual existing ERA5 prep
path additionally reads all fields at1940-01-04T00 and2003-10-11T18: exact
single times,640x1280 Gaussian source,37 levels, all eight required variables.
Stores and metadata identities retained; no C192 dynamics executed here.
This does not certify every hourly field in all10,000 campaign starts.

`--date-manifest` selects only the requested training shift, retains base
parent/split/spacing checks, refuses noncanonical sub-hour/duplicate/leaked/
orphan rows and lattice/year combinations, and pins full input bytes plus
selected dates in directory settings. Legacy lattice selection still works.
Explicit fp64 policy/storage identity now refuses appending to old directories
without that stamp; there is no silent settings migration. Planted dirty
provenance stops the actual entrypoint before ingestion in identity tests.

## Shifted parents

Independent comparison: each of the200 reviewed shifted training parents
against ALL held-out starts; both forward3 h windows included. Exact rows:
`shifted_clearance.csv`, summary`shifted_summary.json`; figure
`shifted_clearance.png/.pdf`. Each shift has50 parents. No independence claim;
the round-3 49 h floor/correlation concern is unchanged.

## Native conservation instrument and controls

Reuses the full-state benchmark mass, energy+lid-pV and geographic AAM
integrals. `--native-budget-audit` opts into per-step native budgets and dtype
receipts; default prognostic equations are unchanged. Heat application emits
per-column requested smoothed heat, actual native-temperature energy change,
and withheld heat. Actual return is not inferred from the intended increment.
Reduction is fp64; signs are positive into internal energy. Existing remap-cycle
accumulation also sums these diagnostics. Exact native output parity is tested.

The first C12 L5 CPU control,20 m/s wind, FAILS the unchanged1e-10 application
bar: requested1.148676301405486e16 J, residual-7288204 J,
relative6.344871907305913e-10. This failure is retained, not renamed a pass.
A pre-registered80 m/s fixture repeat gives requested1.8378737872706662e17 J,
actual1.837873787350673e17 J, withheld0 J, residual-8000672 J,
relative4.353221671186196e-11: PASS for this one heat-application statistic.
Planted actual disabled kernel return gives actual0 J and relative residual1:
FAIL. The bar is never relaxed. Figure`native_heat_control.png/.pdf` shows all
three cases; raw report`native_control.json` and failed test log retained.

C12 L5,80 m/s, one600 s step, native fp64:

| Quantity | Signed endpoint change | Fractional change |
|---|---:|---:|
| Dry mass (kg) |512|2.094451043517247e-16|
| Vapour mass (kg) |0|0|
| Energy (J) |-2.6353617345078886e17|-4.619969074910172e-7|
| Lid pV (J) |4.556217379087974e16|3.1445290857498404e-7|
| AAM (kg m2/s) |-3.0919941326960083e22|-5.37216321061861e-6|

Energy+lid change:-2.1797399965990912e17 J. AAM acoustic/transport increment
-3.09199413192635e22 kg m2/s; remap increment-7696581394432 kg m2/s.
These are operator increments, NOT independently measured physical torques.
Figure`native_budgets.png/.pdf`, exact`native_endpoint.csv`.
Planted mass perturbation is seen as2.444554632033792e15 kg; planted wind
perturbation as4.649664434048245e25 kg m2/s. Native state/grid leaf paths,
shapes and dtypes plus all four precision roles are recorded, not just x64.

**STILL BLOCKED:** mountain/pressure torque, damping torque, their physical
AAM residual and independently measured upstream removed KE are UNMEASURED.
They are JSON null with explicit labels; `conservation_pass` is always false.
The heat-application pass does NOT certify removed-KE/returned-heat equality
or whole-scheme energy/AAM conservation. Existing known energy drift remains.
No physical torque formula or numerical residual tolerance was invented.

## Live precision/default checks

CPU network receipts pin live main
`65eb52f294e66322896b9b0db659f507a0215d5e` by both GitHub API and ls-remote.
`live_main_*.py`, file hashes, full open PR inventory and PR2760/2815 details
and file lists are retained. The geometry fix2760 is merged;2815 is an OPEN
OCEAN-only storage-quantum closure, not selected by this dry dycore-only arm.
No PR is merged/cherry-picked by this work. See`fp32_fix_disposition.json` for
candidate ancestry/source equality. This is a dated source/default audit,
not native fp32 runtime certification. The pilot explicitly uses fp64;
fp32 archive fields remain storage casts. Conservation accumulator already
promotes budgets to fp64 with x64 enabled; no retrospective claim that all
old budgets used fp32. Recheck live state before any future launch.

## Storage, verification and receipts

Final census/figures and exact tables follow below. Legacy-regression receipts
are recorded separately; no storage-capacity approval is inferred.

No automatic dual-review gate exists. All code/results remain PROVISIONAL.
Future GPU pilot still requires complete native source accounting, review of
these changes and the actual launch request. No medium specification changes
are authorized while the owner chooses the accuracy target.

## Final exported numerical tables

Shifted-parent minima, exact50 parents per shift, all held-out starts compared:

| Shift (K) | Min start separation (h) | Min forward-window clearance (h) |
|---|---:|---:|
|-4|2293|2290|
|-2|263|260|
|+2|3173|3170|
|+4|4561|4558|

CPU29756330 completed the final sampled byte audit in42 s. Exact20 pairs:
four existing training stores per shift group, at chronological index
quartiles. Maximum logical pair608460571 bytes; maximum allocated pair
610369536 bytes. Existing temporary maximum7086080 allocated bytes; static
files inventoried separately in`storage_summary.json`. Conservative sampled
projection6225850826928 bytes for10,200 training pairs plus observed temporary
and static overhead; filesystem free17261106679808 bytes. The provisional
80% free-space bound passes. This is NOT a full-archive maximum, future pilot
peak-temp/compression measurement, quota reservation or capacity approval.
`storage_samples.csv` lists every sampled source/output store and exact bytes;
`storage_bytes.png/.pdf` shows separate independently sorted raw/remapped sizes.
The original all-store census was cancelled before exporting any byte summary;
its supersession was registered before the20-pair sample ran.

Live geometry builder SHA256 equals the candidate's:
`664cb4afb28ab75ae1f9308dbf494c356d7db5cc2a9eb46e8186a6aac31e50aa`;
merge2760 is a candidate ancestor. The generic cubed-sphere builder check
is a scoped source audit, not proof of an active native-duo fp32 fixer:
`create_fv3_duo_grid` uses the native six-face context builder. No native fp32
integration/default certification was performed. The generation arm is fp64.
The open ocean-only2815 fixer is unselected here; neither fix was backported.

CPU29756942 completed final CURRENT-code seven-test instrument suite:
**7 passed in80.63 s**, followed by all four Okabe–Ito PNG/PDF figures, exact
native endpoint CSV, software versions, source/default comparison, shifted
summary and`artifact_sha256.json`. The native one-step values are unchanged
from the first passing80 m/s receipt; that prior receipt is preserved as
`native_control_29755923.json`. Opposite-sign withheld cuts retain absolute
debt even when their net cancels. No prediction-array/global determinism claim.
All four PNGs were visually inspected; native CSV dry-mass/energy rows checked
against the native JSON. Exact source path/size rows inspected in storage CSV.

Software: JAX/jaxlib0.10.0,NumPy2.4.4,xarray2026.4.0,Zarr3.2.0,
pytest9.0.3,matplotlib3.10.9. All numerical work, source reads, archive scans,
tests and plots used SLURM CPU with JAX_PLATFORMS=cpu; no GPU allocation.

## Final verification and retained unsuccessful receipts

CPU29757213 COMPLETED0:0,2:28, in separate processes:

- Remap-cycle diagnostic regression:1 passed in100.08 s. The existing planted
  nonzero per-cycle cut now also checks the NEW heat-budget channel at both
  k_split1 and2; dropping the middle cycle must fail.
- Shared NH analytic budget controls:5 passed in3.53 s.
- Existing NH energy/Fortran closure and default-gradient checks:2 passed in
  19.50 s (27 deselected).

CPU29757299 COMPLETED0:0,11 s refreshed the network snapshot AFTER the queue
wait. `round4/live_final/` retains the new timestamp, main API/git receipts,
full open-PR inventory and quota/source-header receipts. Main is still the
same65eb52f294e66322896b9b0db659f507a0215d5e; the original receipts are retained
at the round4 root. This is read-only; no external comments/notifications.

| Job | Final receipt | Interpretation |
|---|---|---|
|29755663|COMPLETED0:0,11 s|initial source/live/quota discovery|
|29755797|FAILED1:0,2:08;13 passed,1 failed|weak20 m/s heat bar genuinely fails; retained|
|29755923|COMPLETED0:0,2:10;14 passed|first passing80 m/s instrument/generator/round3 controls|
|29755827|CANCELLED,6:16|source and real ingestion receipts complete; serial full census not completed|
|29756155|CANCELLED,1:32|all-store census superseded before byte summary; not a measured archive maximum|
|29755842|CANCELLED,12:24|combined compiler-heavy suite has no complete pytest verdict|
|29756320|OUT_OF_MEMORY0:125,4:35|8 GiB isolated legacy multi-arm test has no verdict|
|29756936|TIMEOUT0:0,10:07|32 GiB legacy multi-arm test still has no verdict; remains UNVERIFIED|
|29756330|COMPLETED0:0,42 s|final20-pair byte sample|
|29756942|COMPLETED0:0,1:51;7 passed|final current-code controls and all four figures|
|29757213|COMPLETED0:0,2:28;1+5+2 passed|cycle/analytic/selected-kernel regressions|
|29757299|COMPLETED0:0,11 s|fresh final network snapshot; main unchanged|

Pending dependent finalizers29756101,29756163,29756326,29756335 and29756431
were cancelled without executing their payload. These are scheduling receipts,
not extra scientific results. Only this task's jobs were changed/cancelled.
Storage/finalization requests were reduced while pending to fit measured needs;
legacy multi-arm memory later increased on its measured OOM, not a numerical
threshold or timeout. All logs and actual submitted batch files are retained.

**Review limitations / explicit incomplete launch blockers:** physical torque
and upstream KE-removal accounting remain unfinished; the large existing
Fortran/face-loop/w-heating multi-arm test remains UNVERIFIED. Native fp32,
GPU/C192 trajectory/closure and full-archive/pilot storage maxima were not
measured. These are not waived by the passing smaller controls. No launch or
full conservation approval follows. The medium specification remains unchanged.

No new source after final validation: only this results/protocol documentation.
The tested code is committed through dfeea78239; later369880597c adds only the
retained timeout/verification protocol. Final git diff --check passes.
