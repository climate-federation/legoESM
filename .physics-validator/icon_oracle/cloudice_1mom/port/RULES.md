# ICON NWP cloudice port

The oracle is ICON release-2026.10-public `7de853356c`,
`gscp_cloudice.f90::cloudice` through `microphysics_1mom_schemes.f90::cloudice_run`,
with `gscp_set_coefficients` initialized for `igscp=1`. The Fortran build uses
gfortran 8.5.0, glibc 2.28, `-O0 -ffp-contract=off -fdefault-real-8` and the
non-OpenACC, k-outer path. See [manifest.txt](../banked/manifest.txt) for the
build inputs and library hashes. Comparisons use CPU x64 with the glibc `exp`
hook and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Translation rules

| Rules | Application to cloudice |
| --- | --- |
| R1–R16 | Adopt the [graupel ForTress rules](../../graupel_1mom/port/RULES.md#rules-fortran-pattern--guard--jax-emission). R16 records XLA CPU flush-to-zero behavior on the unmodified driver input. |
| C1 | Preserve the cloudice reciprocal density–temperature product followed by multiplication at `gscp_cloudice.f90:815–817`. Graupel's divide order is distinct. |
| C2 | Carry cloudice's surface predictor ice flux through sublimation and use the mean predictor/corrector ice flux at the surface. The latent-heat nudging diagnostic `qrsflux` uses only rain and snow at the surface, per `gscp_cloudice.f90:1260–1274`. |

## Audit records

- ICON's own `cloudice_1`, `cloudice_2` and `cloudice_3` driver runs passed
  probtest against the release reference with and without `-fdefault-real-8`.
  The ctypes replica matched all 10, 16 and 16 driver variables bitwise and
  passed those three probtests. The fixture archive retains the third-party
  input arrays and digests for the `cloudice_2` invocation.
- Instrumentation and the no-flag control each matched 247/247 banked output
  arrays. The twelve synthetic variants each matched 18/18 arrays and all 37
  coefficients in the JAX hard form. The real case matched 12/18 arrays and
  all 37 coefficients. Its 117 unequal values are in the subnormal/zero range,
  with maximum absolute difference `2.318e-309`. The strict comparison
  returns 1 and records the normal-range mismatch count separately.
  `ftz_control.py` replays the raw case with the same Fortran library and
  verifies it against the bank. It then enables FTZ and DAZ for that library
  call, which changes 117 values and gives 18/18 bitwise arrays against XLA.
- Increasing the rain evaporation process rate by 1% made the base case
  match 3/18 output arrays and produced 18,696 mismatches outside the
  subnormal/zero range. The comparison returned 1.
- The getter test checks the nine BIND(C) reads and setter readback for both
  initialization modes. The harness still runs the kernel at `igscp=1`.
  The `use3dcdnc` and `var_rain_n0` recipes exercise the cloudice call after
  dropping the graupel-only argument or ignoring its mode flag in `igscp=1`.
  Graupel's public coefficient dictionary keeps its original keys, types and
  bits. An initial full suite caught an integer getter added to its gradient
  inputs. The coefficient comparison with HEAD and the end-to-end gradient
  recheck passed after restoring that interface.
- Water budget is `sum(rho * dz * (q_after - q_before)) + dt * precip_surface`
  for the five species, including the cloud ice surface flux.
  The real input closes to roundoff in the oracle. Synthetic fixture residuals
  reach `7.2253e-5 kg/m²` where ICON clips negative values. In the
  `ldass_lhn` replay, the largest residual is at zero-based cell 34, level 4
  with pre-clip vapor `-1.4680e-7 kg/kg` after nucleation.
  The smooth temperature band reserves melted ice before applying the cold
  sink limiter. The temperature-only residual in synthetic column 122 drops
  from `0.508 kg/m²` to roundoff. At the combined default, clipping and
  positive-part shaving leave residuals of up to `1.1535e-2 kg/m²` on
  the base fixture and `5.0867e-10 kg/m²` on the real fixture.

## Votes supplied with stage 1

The task supplies the adopted outcomes. Individual ballot messages were not
included in the task record.

| Vote | Adopted outcome | Author Codex | GLM | Claude |
| --- | --- | --- | --- | --- |
| V1 | New cloudice module reuses public graupel and switch helpers | adopted | ballot unavailable | ballot unavailable |
| V2 | Select `icon_cloudice` through `MicrophysicsConfig` | adopted | ballot unavailable | ballot unavailable |
| V3 | GSAM → cloudice → GSAM, five minimum tracer slots | adopted | ballot unavailable | ballot unavailable |
| V4 | BIND(C) getter and setter checks against the coefficient/config path | adopted | ballot unavailable | ballot unavailable |
| V5 | Omit non-OpenACC identity calls (R14) | adopted | ballot unavailable | ballot unavailable |
| V6 | Twelve synthetic recipes plus ICON driver checks and real fixture | adopted | ballot unavailable | ballot unavailable |
| V7 | Five graupel width families, defaults, gap and gradient protocol | adopted | ballot unavailable | ballot unavailable |
| V8 | No vote supplied | — | — | — |
| V9 | Add a validating AMIP deck selecting only the new microphysics | adopted | ballot unavailable | ballot unavailable |

## Implementation choices without separate ballots

- The real fixture is banked with its original subnormals. The executable
  comparator retains a strict bitwise verdict. Pytest also checks the
  normal-range mismatch count, per the graupel R16 precedent.
- The temperature transition shares the available ice between melt and cold
  sinks. Independent arm limits produced 0.508 kg/m² of excess column water
  on zero-based synthetic column 122 before this change.
- The presence/limiter checks use the finite-difference ladder plus the VJP
  adjoint identity. A single `eps=1e-7` missed their VJP cotangent projections.
- All existing AMIP decks fail validation with a scheme-only override.
  The deck inherits `amip_ifs49r1.yaml` and selects Sundqvist cloud fraction
  and the host Bechtold ascent. The inherited resolved-cloud and faithful
  IFS-ascent options have scheme-specific validation guards.

## Smooth-path verification

The gap score is the largest per-column discrepancy across output arrays.
Each array uses its whole-fixture hard maximum as the scale. All 78
fixture/width combinations are asserted column by column at `rtol=1e-6`,
`atol=1e-12`. A zero width recovers the oracle switch for each family.

| Width at default | Maximum gap | Reverse-mode check |
| --- | ---: | --- |
| Presence | 0.445723 | FD ladder and adjoint identity |
| Temperature | 0.596819 | `check_grads` and FD ladder |
| Limiter | 0.029028 | FD ladder and adjoint identity |
| Positive part | 0.025099 | `check_grads` and FD ladder |
| Comparison | 0.043032 | `check_grads` and FD ladder |
| All five | 0.596819 | Default-state gradients used in every check above |

The VJP changes when each width is set to zero on its gradient test columns.
The selectable GSAM–cloudice–GSAM path has a finite nonzero reverse gradient
of precipitation with respect to input vapor. The three runs passed
19 oracle/budget/dispatch tests, 80 smoothing tests and 5 gradient tests.

## UNCOVERED

OpenACC, `__LOOP_EXCHANGE`, other `igscp` kernel paths, ICON saturation
adjustment, and strict output bits for the real fixture's subnormal range
(R16). The coverage below is the union over the 13 banked fixture calls.
It excludes the separate driver self-check and getter runs.

156/216 arms reached. The 60 remaining arms follow. See [coverage.json](../banked/coverage.json) for counts.

- `gscp_cloudice.f90:405` — `ELSE`
- `gscp_cloudice.f90:415` — `ELSE`
- `gscp_cloudice.f90:435` — `438: lorig_icon`
- `gscp_cloudice.f90:435` — `ELSE`
- `gscp_cloudice.f90:456` — `ELSE`
- `gscp_cloudice.f90:461` — `ELSE`
- `gscp_cloudice.f90:466` — `ELSE`
- `gscp_cloudice.f90:471` — `ELSE`
- `gscp_cloudice.f90:476` — `ELSE`
- `gscp_cloudice.f90:481` — `ELSE`
- `gscp_cloudice.f90:510` — `510: izdebug > 15`
- `gscp_cloudice.f90:515` — `515: izdebug > 20`
- `gscp_cloudice.f90:521` — `521: izdebug > 50`
- `gscp_cloudice.f90:694` — `694: isnow_n0temp == 1` (compile-time constant)
- `gscp_cloudice.f90:694` — `ELSE` (compile-time constant)
- `gscp_cloudice.f90:898` — `ELSE`
- `gscp_cloudice.f90:916` — `916: iautocon == 0` (compile-time constant)
- `gscp_cloudice.f90:916` — `(no arm taken)` (compile-time constant)
- `gscp_cloudice.f90:964` — `ELSE`
- `gscp_cloudice.f90:975` — `ELSE` (compile-time constant)
- `gscp_cloudice.f90:1022` — `ELSE`
- `gscp_cloudice.f90:1029` — `ELSE`
- `gscp_cloudice.f90:1051` — `ELSE`
- `gscp_cloudice.f90:1057` — `(no arm taken)`
- `gscp_cloudice.f90:1100` — `(no arm taken)`
- `gscp_cloudice.f90:1130` — `ELSE`
- `gscp_cloudice.f90:1163` — `ELSE` (compile-time constant)
- `gscp_cloudice.f90:1209` — `ELSE`
- `gscp_cloudice.f90:1236` — `ELSE`
- `gscp_cloudice.f90:1264` — `ELSE`
- `gscp_cloudice.f90:1288` — `1288: izdebug > 15`
- `gscp_cloudice.f90:1290` — `1290: qr(iv,k) < 0.0_wp`
- `gscp_cloudice.f90:1290` — `(no arm taken)`
- `gscp_cloudice.f90:1294` — `1294: qc(iv,k) < 0.0_wp`
- `gscp_cloudice.f90:1294` — `(no arm taken)`
- `gscp_cloudice.f90:1298` — `1298: qi(iv,k) < 0.0_wp`
- `gscp_cloudice.f90:1298` — `(no arm taken)`
- `gscp_cloudice.f90:1302` — `1302: qs(iv,k) < 0.0_wp`
- `gscp_cloudice.f90:1302` — `(no arm taken)`
- `gscp_cloudice.f90:1306` — `1306: qv(iv,k) < 0.0_wp`
- `gscp_cloudice.f90:1306` — `(no arm taken)`
- `gscp_cloudice.f90:1368` — `1368: izdebug > 15`
- `gscp_data.f90:302` — `302: igscp == 2`
- `gscp_data.f90:310` — `ELSE`
- `gscp_data.f90:316` — `ELSE`
- `gscp_data.f90:318` — `318: igscp == 2`
- `gscp_data.f90:330` — `ELSE`
- `gscp_data.f90:336` — `ELSE`
- `gscp_data.f90:342` — `ELSE`
- `gscp_data.f90:348` — `ELSE`
- `gscp_data.f90:354` — `ELSE`
- `gscp_data.f90:360` — `ELSE`
- `gscp_data.f90:366` — `366: igscp == 2 .AND. PRESENT(lvar_rain_n0)`
- `gscp_data.f90:389` — `(no arm taken)`
- `gscp_data.f90:403` — `403: PRESENT(idbg)`
- `gscp_data.f90:404` — `404: idbg > 10`
- `gscp_data.f90:404` — `(no arm taken)`
- `gscp_data.f90:424` — `424: lvariable_rain_n0`
- `gscp_data.f90:424` — `ELSE`
- `gscp_data.f90:434` — `434: igscp == 3`

## Post-implementation votes (2026-12-17; author codex / GLM / Claude)

- U1 — Deck uses the `amip_ifs49r1` include, `microphysics: icon_cloudice`,
  `clouds: sundqvist`, and `bechtold_use_ifs_ascent: false` — a/a/a.
- U2 — The smooth temperature band shares cloud ice between melting and cold
  sinks. The hard form is identical — a/a/a.
- U3 — The real-input fixture asserts bitwise equality except at subnormal
  magnitudes (R16). The FTZ control passed 18/18 — a/a/a.

The nine guardrail failures on this head are identical to those on main
`8cd2c279d2` (job 11808863) and are pre-existing. They comprise four files
flagged by `test_no_hardcoded_constants`, the inline coefficient in
`si3_orca2_state`, three `test_param_collector` tests, and
`zhang_mcfarlane` buildability.

## Lane support

| Lane | Cloudice |
|---|---|
| Hydrostatic MPAS column loop | Runs |
| FV3-duo column loop | Runs |
| Lat-lon C-grid and Gaussian spectral column loops | Runs |
| Closed standalone FV3-duo (faces, windows and SPMD) | Raises. Its native moist update delegates to the three-slot Kessler bridge (`component_factory.py`, `model_driver.py`). |
| Compiled cube, lat-lon (including MPI/SPMD), and column-grid pipeline adapter | Runs |
| Standalone spectral PE (sigma, RK or leapfrog) and SPEEDY | Runs |
| Standalone spectral PE (hybrid) | Runs |
| Plane CompressibleEuler/CRM, including RCEMIP, MPI RCE, GATE and LBA | Runs |
| MPAS CompressibleEuler NH (including moist RCEMIP long runner) | Runs |
| Legacy cube nonhydrostatic physics callback | Runs through the factory |
| Direct nonhydrostatic selections in `ModelDriver` (MPAS, Gaussian spectral, plane and ICON without its column adapter) | Raises. The loop in `model_driver.py` lacks native NH state initialization and tendency routing for these selectors. Use the dedicated driver where available. |
| ICON-NH column loop | Raises. The adapter lacks per-species interface sedimentation fluxes. `component_factory.py` and `icon_nh_column.py` require interface sedimentation fluxes for mass, momentum and energy transfer. |
| Spectral LES (BOMEX, DYCOMS, RICO) and pseudo-incompressible plane adapter | Runs |
| SCM | Runs |
| SCM RCE campaign API and LES turbulence tuning | Runs via the shared SCM adapter. |
| Coupled `run_coupled.py` | Runs on the supported host lane (MPAS, spectral, compiled or FV3-duo column). Closed FV3-duo raises as above. |
| Joint learned physics | Raises. `physics_pipeline.py` has no trained Cloudice output model. |

## OPEN: needs decision

Closed FV3-duo needs a native multi-species moist bridge. ICON-NH needs per-species interface sedimentation fluxes. Joint learned physics needs a trained model with Cloudice outputs. Native NH through `ModelDriver` needs its own state initialization and physics tendency routing.

## PR #2968 review record (stages 1-5, final head cedd30ca53)

Codex lead author; reviewers GLM (glm-5.4) + Claude.
- GLM round 1 (infra diff at 23a48ddd3f): FIX, 7 findings (SCM vs MPAS-only validation; w source via `state.v is None`; model_type "mpas"; cold-start vs restart number-tracer units; kessler_variant only in validate_strict; latitude broadcast/radians; registry count guard). Dispositions checked against the code: F3 and F6 were misreads (GLM agreed), F4 pre-existing on main (logged under open issues), F1/F2/F5/F7 follow existing precedent or are pinned by tests; stage 5 made the lane validation explicit.
- GLM round 2 (cedd30ca53): SHIP, all seven dispositions accepted, no new defects. Non-blocking: pin a test for a CRM load whose slot-9 stamp mismatches (N_s run from an n_inact checkpoint) to confirm slot 9 is refilled from the template.
- Claude (cedd30ca53): SHIP. Read the infra diff (tracers, checkpoint load, lane validation, plane/CRM slot 9, kessler variant dispatch) and the cloudice/graupel refactor; other configurations bitwise unchanged per jobs 11808863 and the stage-2/3/5 main comparisons; all remaining test failures identical on main 8cd2c279d2.
- Gemini tiebreak: not needed (no disputed finding).
- Post-implementation votes W1-W7 (author codex / GLM / Claude; stage-2/3 unvoted decisions): W1 cloudice2mom donor-capacity sharing a/a/a; W2 MPAS dp/g and hybrid omega a/a/a; W3 compiled self-collection constants a/a/a; W4 ICON Kessler smooth default bounds the transfer to available cloud water (ICON's SB autoconversion lacks cloud_num^2, gscp_kessler.f90:432; literal hard form at widths 0) a/a/a; W5 ICON Kessler l_cv default False b/a/a -> a; W6 LHN flux via the half-level slot a/a/a; W7 1e-12 gap floor + FTZ replay a/a/a.
