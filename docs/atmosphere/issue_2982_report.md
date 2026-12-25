# Issue 2982 — ICON-NH gradient diagnosis and ERA5 startup inventories

2026-12-24. Local branch `fix/icon-nh-era5-inventory`; no push, GitHub write,
other-worktree edit, git-config-file change, production-default change or remap.
Preregistration: [issue_2982_prereg.md](issue_2982_prereg.md), committed before
measurement at `1edb4c4431`.

## Findings

**CONFIRMED:** the constant-tracer compilation sensitivity comes from roundoff
near the non-differentiable origin of the relative PPM slope limiter. It is
not evidence of two JAX subgradient conventions at the same exact tie, and
identical output cotangents do not remove it. The smooth non-constant tracer
passes finite differences in both compilations. Production transport and AD
are unchanged; the limiter's unconditional C1 docstring is corrected.

**CONFIRMED:** the ICON-NH ERA5 startup now logs global source/model dry air
and water with an operational, order-dependent attribution. It returns the
same native state object; the direct diagnostic test checks every native
leaf's bytes. These are initial-state differences, not measured running leaks.

## Part 2 — gradient, investigated first

The existing level-3 terrain/JW fixture is reused: 1,280 cells, 20 levels,
30 km lid, 2 km mountain, 900 s step, two passive tracers, fp64, CPU with
8 virtual devices available and a 3-device replicated mesh. JAX and jaxlib
are 0.10.2 in the supplied environment. The original full scalar loss is
retained in `test_gradient_matches_global`; its current constant-tracer gap
is 1.3772014752613e-4. The earlier PR's 1.71465928e-4 is historical, not
claimed as the current compiler's exact value. Sharded/replicated parity
keeps the existing 1e-10 gate.

| Field that differs | Single-device | Replicated-global |
|---|---|---|
| Compilation | public model JIT | same global step inside shard_map |
| Devices used | 1 | 3 |
| Geometry representation | model closure | explicit replicated array arguments |

No timestep, state, grid, transport config or smoothing width differs within
a tracer comparison. The scalar diagnostic is `sum(rho*q_second**2)` to avoid
cancellation against the much larger theta-squared term. The control tracer
is `1 + 0.2*cos(lat)*sin(lon) + 0.3*z/max(z)`; its range is
0.8010357211–1.4992334859, varying horizontally and vertically.

| Second tracer | Original gradient gap | Identical-seed VJP gap | Exact-origin override | Near-origin override |
|---|---:|---:|---:|---:|
| constant | 0.000137720147513 | 0.000137720147513 | 0.000137720147513 | 4.66612036947e-15 |
| smooth | 1.30333056134e-15 | 1.30333056134e-15 | 1.30333056134e-15 | 1.30333056134e-15 |

Gaps are max absolute input-tracer-gradient difference divided by the
single-device gradient's max absolute value. Forward tracer differences
between compilations are at most 1.1102230246e-15. Replacing the scalar-loss
backward seed by one identical explicit output cotangent leaves the constant
gap: loss cotangent reduction is not its cause. Both paths call the same
`icon_nh_step` with the same model configurations; the observed forward
change is roundoff, not a different transport algorithm.

Probe-only interventions preserve `_min_nonneg`'s primal and either zero its
tangent only at `a+b<=0`, or in `a+b<=1e-12`. Whole-native-state SHA256 hashes
match the original **within each compilation**, for both tracers and both
interventions. Cross-compilation hashes differ. These hashes certify those
probe forwards; they do not justify adopting the near-origin surrogate.

Central finite differences use h=1e-4 and h=5e-5. The coordinate direction
uses each case's original maximum-gap location; the smooth direction is
`cos(lat)*cos(lon)*(0.5+z/max(z))`. Each row shows AD and the two FD values.

| Tracer/direction | Compilation | AD | FD h=1e-4 | FD h=5e-5 |
|---|---|---:|---:|---:|
| constant/coordinate | single | 2.16338964867 | 2.16346716115 | 2.1634782388 |
| constant/coordinate | replicated | 2.16379597394 | 2.16346716115 | 2.1634782388 |
| constant/smooth | single | -0.3729689759 | -0.372963950213 | -0.372963713744 |
| constant/smooth | replicated | -0.372964407729 | -0.372963941118 | -0.372963713744 |
| smooth/coordinate | single | 2.64126988008 | 2.6412698935 | 2.6412698935 |
| smooth/coordinate | replicated | 2.64126988008 | 2.64126991169 | 2.6412698935 |
| smooth/smooth | single | -0.318608374889 | -0.318608363159 | -0.318608363159 |
| smooth/smooth | replicated | -0.318608374888 | -0.318608363159 | -0.318608363159 |

The non-constant rows pass rtol=1e-5, atol=1e-7 at both steps. Constant-field
FD values are reported, not forced through a smooth-function equality gate:
the origin has no unique derivative. Suppressing near-origin tangents closes
compilation parity but does not make the constant-field AD equal its FD.

### Which derivative is taken?

The observed limiter inputs are `a=abs(slope)` and `b=2*(q-cmin)`. The corrected
callback observer reproduces the original gap exactly,
1.3772014751276397e-4, and synchronizes effects before reading records.
At cell 0, level 3, on the constant tracer:

| Quantity | Single-device | Replicated-global |
|---|---:|---:|
| a | 1.7367395405875742e-16 | 9.847405357728631e-17 |
| b | 2.220446049250313e-16 | 0 |
| partial with respect to a | 1 | 0 |
| partial with respect to b | -1.0442185708950976e-17 | 1 |

Thus the single computation locally follows the absolute-slope input;
the replicated computation follows the neighbour-bound input. These are
**different roundoff-displaced operands**, not the same exact tie. There are
1,411 exact origin locations in the single observation and 1,523 in the
replicated observation; each has 24,320 of 25,600 slope locations within the
probe's 1e-12 neighbourhood. The top boundary has b≈2 and is outside it.
The output-gradient worst coordinate need not have different local partials:
the adjoint accumulates neighbouring contributions.

At positive smoothing width, both compilations use the inactive branch's
(0,0) computational derivative at a=b=0. Mathematically, for positive t and
the legal default width w, f(t,0)=f(0,t)=0 but f(t,t)=t*(1-w/4). The axes and
diagonal cannot be represented by one derivative at the origin. Width zero
instead dispatches to `jnp.minimum`; its hard-limit tie rule is not the
positive-width origin convention. The analytic origin check records this
limitation; it does not change it.

**Decision:** no production numerical fix is dictated. A local tangent
suppression is a new surrogate derivative. A genuinely C1 origin treatment
needs a nonvanishing regularisation scale and generally changes forward
values. Existing `core/smooth.py` does not uniquely dictate either choice
while preserving the current default forwards bit for bit.

## Part 1 — real cached ERA5 start

The only ICON-NH deck found is `config/icon_port/icon_nh_tmx.yaml`; it leaves
levels, resolution, timestep and inputs to the CLI. `run_amip.py --nlev` and
`GridConfig.nlev` both default to **40**. There is no committed ICON-NH/ERA5
production deck with an explicitly pinned level count. The measurement is
therefore **resolved-default L40**, not a claim about a hidden production deck.

The original 2001 cache has no root Zarr metadata and fails with
`GroupNotFoundError`; missing material was not reconstructed. The available
complete cache used is:

`/scratch/b/b381103/sfno_era5_pool/legacy_1979-01-01.zarr`

This is real **daily-mean, CDO nearest-neighbour-preprocessed ERA5**, 180×360,
37 pressure levels from 1 to 1000 hPa, one timestamp. Its metadata history
records `-remapnn,r360x180 -seltimestep,1` on the ERA5 `1D` pressure archive.
Actual and requested timestamp are both 1979-01-01 00:00:00. This comparison
is against that cached product; its earlier preprocessing error relative to
native ERA5 is not measured. This `load_era5_ic` startup supplies vapour only; optional condensate fields
of ERA5Slice are not loaded by that path.

Startup uses the real driver, ICON subdivision 3, flat target terrain,
Kessler, ICON TMX, gray radiation, no convection or gravity-wave drag,
fp64, default 600 s timestep, and the unchanged ICON 23.5 km height lid.
There is no integration step. The deck's physics choices are reused;
resolution/flat terrain are explicit probe choices, not a production change.

Measured at clean source revision `78cff7ef6b834579b61087069bea3230e7a10817`.
Area is 510101140207791.7 m². Input metadata SHA256:
`6f33509c29759a922e46e4a4df3144470a93629db519186843d5747b60280d8b`.
Full input-tree (relative paths and contents) SHA256:
`881d7b4f1a12ec5e5bc7103b84566be6211b02bd147c25ae9bce38cc7e9a64ad`.

| Stage | Global dry air [kg] | Global water [kg] | Dry air [kg/m²] | Water [kg/m²] |
|---|---:|---:|---:|---:|
| source_full | 5.11329195338e+18 | 1.16760963035e+16 | 10024.074737989 | 22.889767113 |
| horizontal | 5.11919409663e+18 | 1.17017121562e+16 | 10035.645273307 | 22.939984316 |
| humidity_floor | 5.11919409663e+18 | 1.17017121562e+16 | 10035.645273307 | 22.939984316 |
| terrain | 5.24528539408e+18 | 1.2208409171e+16 | 10282.834090392 | 23.933310884 |
| finite_lid | 5.08393021204e+18 | 1.2207929417e+16 | 9966.514111244 | 23.932370377 |
| height_sampled | 5.08393189698e+18 | 1.22062444821e+16 | 9966.517414383 | 23.929067238 |
| model | 5.08304965101e+18 | 1.22043694349e+16 | 9964.787863332 | 23.925391404 |

| Operational increment | Dry air [kg/m²] | Water [kg/m²] |
|---|---:|---:|
| horizontal | +11.570535318 | +0.050217203 |
| humidity_floor | +0.000000000 | +0.000000000 |
| terrain | +247.188817085 | +0.993326568 |
| finite_lid | -316.319979147 | -0.000940508 |
| height_sampled | +0.003303139 | -0.003303139 |
| model | -1.729551051 | -0.003675834 |

The overall source-to-model change is -3.024230236171264e16 kg dry air
(-59.286874657 kg/m²) and +5.28273131493558e14 kg vapour
(+1.035624291 kg/m²). Source-to-model totals include intentional terrain/domain
changes. Against the **same target terrain and finite lid**, the remaining
change is -1.726247912 kg/m² dry air and -0.006978973 kg/m² vapour.

The source reference is a documented pressure-level reconstruction: global
midpoint-cell areas (positive for either latitude direction, using grid.radius),
piecewise-pressure-linear q trapezoids with the ingestion's log-p boundary
sampler, held q beyond supplied levels, p_top=0, below-ground levels excluded.
It is not the unavailable ERA5 model-level inventory. The source and raw
horizontal stages use the same domain convention; terrain and finite-lid
changes are explicit. `height_sampled` switches to actual native q samples
on fixed interface dp weights. Its remaining change to `model` switches to
actual rho*dz layer masses at fixed native q. This separates humidity
reconstruction/sampling from native mass discretisation operationally;
it does not uniquely isolate hydrostatic adjustment from every vertical
approximation or infer a running source/sink.

The startup JSON tag is `ERA5_START_INVENTORY`, with stages, kg increments,
input path, requested year, dtype, nlev, cell count and area. Dry starts report
source vapour and the model's deliberate omission rather than disguising it.
No inventory discrepancy is corrected, clipped, or made into a new startup
refusal. Existing input/manifest refusals remain active.

## Verification and decisive receipts

All JAX/model work ran on SLURM compute nodes through the supplied
`node.sbatch 64 TASKFILE NPAR` (NPAR 1–4), at most two submitted node jobs
at a time, each with the supplied one-hour limit. No interactive or login-node
JAX/model execution. `PYTEST_ADDOPTS=-s` exposes measurements without changing
tolerances. No skip/xfail/test deletion was introduced.

Raw logs are in `/scratch/b/b381103/issue_logs/campaign_2026-12-24/logs/`:

* `i2982finalinv.tests_unit_test_era5_icon_height_columns.py.log`:
  **13 passed**; three orientation/radius variants print
  `INVENTORY_CONTROL caught 1% nonzero dry-air and water loss; state bit-identical`.
* `i2982real3.scripts_validate_icon_nh_era5_start.py.log`:
  **1 passed**; `REAL_ERA5_INVENTORY` stamps clean revision, actual timestamp,
  dimensions, levels, source tree hash and the table above.
* `i2982v2driver...test_era5_ic_through_the_driver.log`: **2 passed**;
  the existing dry/moist driver fixtures now require exactly one startup record
  and compare its dry mass to the model's native diagnostic.
* `i2982origgrad...test_gradient_matches_global.log`: **1 passed**;
  `public_tracer_1=0.00013772014752613`, unchanged sharded-parity gate.
* `i2982fullparity.tests_parallel_test_icon_nh_spmd_parity.py.log`:
  **10 passed in 805.02 s** at code revision `0211abd110`. Its `ICON_GRAD_DIAG`
  object exactly matches the earlier numeric records, including both FD scales,
  identical seeds and forward hashes. Its corrected `ICON_BRANCH_DIAG` also
  passes the observation and analytic-origin gates: partials [0,0], one-sided
  axes/diagonal values [0,0,0.99975]. `FD_CONTROL` confirms rejection of 1% adjoint
  errors in both compilations. An earlier observer with a global max-operand
  filter failed its nonempty gate (because the boundary b≈2 discarded every
  call); the corrected observer retains both tracer observations. That failed
  instrument version is not cited as a green full test.
* `i2982ctl_inv...control_inventory.py.log`: **3 failed**, intentionally:
  a 1% pressure-integral loss breaks the analytic reference test; a 1% native
  inventory misreport breaks the known-answer test; suppressing the startup
  logger gives `assert len(records) == 1` with zero records.
* `i2982ctl_grad2...control_gradient.py.log`: **1 failed**, intentionally:
  after multiplying the actually computed adjoint by 1.01, the unchanged FD
  gate rejects AD=-0.3217944586374415 against FD=-0.3186083631590009 at both
  h values. An earlier mutant runner failed before injection due to a dedented
  marker mismatch; that run is not counted as evidence.
* `i2982private...test_no_private_cross_imports.py.log`: **6 passed**.
* `i2982constants...test_no_hardcoded_constants.py.log`: **7319 passed,
  2 existing definition-site skips**; no new skips.
* `i2982regrid...test_regridding_cubedsphere.py.log`: **11 passed**.
* `i2982fulldriver.tests_atmosphere_nonhydrostatic_unit_test_icon_nh_driver_lane.py.log`:
  **45 passed in 221.59 s** at code revision `0211abd110`.
* Final requested inventory/driver/parallel total: **68 passed**, plus the real
  startup probe and the ratchets above. All submitted node jobs have finished.
  Only documentation/wording changed after the final test-code revision.

The committed probes are the extended parallel parity and ERA5 unit/driver
tests and `scripts/validate/icon_nh_era5_start.py`. The scratch control runners
only inject faults into those committed checks; they do not alter production
files. Native-byte equality, planted loss, parsed startup-record, identical
cotangent, finite-difference and forward-hash gates are the mechanical checks.
Conservation needs no compensating source/sink: no prognostic, flux, energy or
momentum equation changes. The single production transport-file edit is its
docstring. A stdlib AST comparison of `icon_nh_tracers.py` against
`1edb4c4431^`, removing docstrings and source attributes, prints
`TRANSPORT_AST_IDENTICAL after removing docstrings: True`. The diff under
`config/` and driver `config.py` is empty. `git diff --check` passes.

## Choices recorded for the vote

The user explicitly required choices to be listed instead of asking questions
during the run. These are disclosed choices, not a claim of a completed
Claude/GLM/author ballot. Two independent reviewer agents reviewed the diff;
the inventory reviewer approved the diagnostic conventions and split, and
the gradient reviewer approved the FD gate and probe-only cutoffs. A read-only
Claude CLI review was attempted with its state confined to the allowed scratch
directory; it returned `Not logged in · Please run /login` (receipt:
`i2982/claude_review/result.txt`). No GLM tool is available in this session.
Those exact reviewer identities/ballots are **not claimed**.

| Choice made | Alternative(s) | Reason / status |
|---|---|---|
| Informational startup JSON, no acceptance threshold | Warning or hard gate | Request is to state difference; no new run refusal/default. |
| Names `ERA5_START_INVENTORY`, `source_full`, `horizontal`, `humidity_floor`, `terrain`, `finite_lid`, `height_sampled`, `model`, `increments_kg`, `water_vapour_kg` | Text-only log; generic total-water label | Machine-readable stages; source has only vapour and initial condensates are zero. Model sums named water mass species. |
| Public helper names `pressure_level_inventory`, `era5_icon_inventory`, beside the existing height converter | New diagnostics module; inline driver formulas | Reuse ingestion sampler/regrid dependencies and existing integral primitives with the smallest module diff. |
| Carry the loaded slice as `col["era5_source"]` through the private driver bridge | Reload input for the diagnostic; change return type to tuple | One source load for initialization/report; no prognostic or public config field added. |
| Analytic fixtures reuse T0=220 K, P0=100000 Pa and PLEV; q=.01, flat L40, reversed latitude and doubled radius; q=.01*p/P0 for the separate quadrature test | Existing eight-level dry-only fixture; varying horizontal humidity | Constant q gives exact independent finite-lid air/water totals; varying-pressure q checks trapezoids. Native density is manufactured to the known column integral; this is a diagnostic test, not an EOS-balanced integration. |
| Pressure-linear q trapezoids; log-p boundary samples | Exact integral of log-p reconstruction; model-level source data | Reuse existing sampler and column diagnostic; reference is explicit and analytically testable. Inventory reviewer A; author A. |
| Full-source p_top=0, then explicit finite-lid stage | Truncate source to a separately remapped lid from the outset | Makes intentional domain change visible. No zero-pressure prognostic created. |
| Positive midpoint-cell source areas on the model radius, global polar caps; sort longitude for widths then restore order | Gaussian quadrature; reject descending latitude; fixed Earth radius | Reuse existing edge function, retain data ordering; test descending latitude and doubled radius. Assumes a global source, as this ERA5 lane does. |
| Promote `_cell_edges` to `cell_edges_from_centers` unchanged | Duplicate midpoint code; import private helper | Existing nonuniform/descending helper reused; no operator arithmetic changed. |
| Operational stage order horizontal→floor→terrain→lid→sample→native | Different path attribution; combined remainder | Telescopes; humidity representation and layer-mass changes distinguished without claiming unique causal attribution. Reviewer A; author A. |
| Water floor reported separately, no new floor | Combine with regrid | Mirrors existing converter np.maximum(q,0); measured zero in this cache. |
| Real cached daily-mean 1979 regular product after 2001 metadata failure | Use hourly Gaussian 2020 cache (different cell convention); fetch/reconstruct missing 2001 | Already complete local input; no downloads, input changes or hidden fill. Reviewer A; author A. |
| Resolved-default L40, resolution 3, flat terrain, no integration; deck physics, default 600 s | Claim an unprovided production deck; terrain campaign or longer run | L40 follows both CLI and driver defaults. Horizontal resolution/terrain are bounded startup-probe choices; no production config edited. |
| Source metadata and full-tree hashes, actual single timestamp, git dirty/diff hashes | Requested date and path only | Prevent nearest-time/source/revision ambiguity. Hash files read-only. |
| Fresh scratch output directory each startup probe | Override version guard; reuse old manifest | Existing manifest guard refused revision drift and remains intact. |
| Existing level-3/JW/terrain gradient fixture, 3-device replicated mesh | New fixture/resolution/device count | Reuse the reported failure lane unchanged. |
| Smooth tracer `1+.2 cos(lat) sin(lon)+.3 z/max(z)` | Horizontally smooth but vertically constant tracer | Avoids the vertical flat-origin pathology in the second tracer. |
| q-only squared diagnostic, plus retained original full loss | Large theta-squared term only | Makes tracer finite differences resolvable; original discrepancy also reproduced. |
| Both smooth and maximum-gap coordinate directions; central h=1e-4,5e-5 | One direction/one step; full finite-difference Jacobian | Two scales expose truncation/cancellation while remaining cheap. |
| New FD rtol=1e-5, atol=1e-7; analytic budget rtol=1e-12; no relaxed existing gate | Existing looser whole-step FD 1e-4; exact equality | Measured smooth errors far below gate; planted 1% derivative/inventory losses fail. Gradient reviewer A; author A. |
| Probe exact-origin cutoff 0 paired with 1e-12; analytic origin displacement 1e-14 | Magnitude-relative roundoff band; other displacements | Diagnostic interventions only, well above observed ~1e-16 operands; never selected in production. Gradient reviewer A; author A. |
| Callback records both tracers, sample first 12 positive-sum locations, original worst coordinate (3,18), counts, and effect barrier | Filter by global operand max; inspect only maximum-gradient row | Initial filter failed because boundary b≈2; nonempty gate exposed it. Samples are illustrative, counts cover full arrays. |
| 1% nonzero loss/adjoint mutations | Zero perturbation or a check that cannot fail | Large compared with roundoff and directly changes the measured nonzero quantities. |
| Keep all production numerics/defaults/configs and document the limitation | Adopt probe surrogate; introduce new smoothing scale | No uniquely dictated, true-derivative, bit-identical fix. Gradient reviewer A; author A. |

## Design options left open; nothing implemented

* **Limiter:** retain the measured limitation (no new scientific choice);
  or design a globally C1, free-stream-preserving origin regularisation
  (moderate numerical work, new scale choice, forward/budget/gradient remeasurement);
  or explicitly adopt a surrogate AD convention (small code diff but a scientific
  derivative choice and FD mismatch at the kink). The probe override is not
  recommended as an automatic correctness fix.
* **Inventory:** keep the report (zero state impact); conservatively remap
  horizontal layer masses and water with terrain-aware overlap followed by a
  conservative vertical remap (substantial mesh-overlap/terrain/pressure work);
  or impose global rescaling (cheap code, changes hydrostatic/thermodynamic state
  and local budgets; not adopted). Existing cube/curvilinear conservative helpers
  are not a drop-in, certified ICON triangle/height initializer. Any conserving
  initializer needs a design decision about finite lid and terrain, plus water,
  energy, momentum and hydrostatic-balance gates. No remap or mass fixer is added.
* Native model-level ERA5 water including condensates, native-grid preprocessing
  error, terrain-production runs and a pinned ICON-NH/ERA5 production deck remain
  unmeasured/unprovided; this task does not fabricate them.

UNVERIFIED: Claude CLI review was blocked by missing authentication; no GLM tool is available; the diagnostic reference
is not ERA5 model-level truth; no running climate integration or global remap
conservation claim is made. JAX grad/jvp/vjp/debug.callback/effects_barrier APIs
were read from installed source, and runtime checks cover their use here.
