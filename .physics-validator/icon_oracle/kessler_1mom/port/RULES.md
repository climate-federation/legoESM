# ICON Kessler ForTress audit

Source is ICON 2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
Paths below refer to that checkout. The legoESM base and compiler are pinned
in [banked/manifest.txt](../banked/manifest.txt).

| Rule | Source and emitted behavior |
| --- | --- |
| Dispatch and coverage | `src/atm_phy_nwp/mo_nwp_gscp_interface.f90:770–794` selects NWP case 9. `src/physics_granules/microphys_1mom/microphysics_1mom_schemes.f90:394–474` forwards to `kessler` without normalization. `gscp_data.f90:41` initializes `iautocon=1`. Only that arm runs in the bank. |
| Initialization | Use ICON `microphysics_1mom_init` at `igscp=9` and `init_satpres_coeffs`. The shared coefficient initializer reproduces the relevant `gscp_data.f90:372–400` arithmetic. The five banked coefficients are `zconst, zvz0r0, c1es, c3les, c4les`. Both saturation table modes are covered. `mo_thdyn_functions.f90:94–108` calls Tetens when `ipsat <= 1`. The port calls shared `qsat_rho`. |
| Ordering | `gscp_kessler.f90:349–510` propagates the predictor, previous exit flux, and fall speed from the model top to the surface. The diagnostic `kstart` only applies at `535–550`. All surface rates reset and, with LHN active, all flux diagnostics reset before the scan. |
| Arithmetic | Follow the [graupel ForTress rules](../../graupel_1mom/port/RULES.md). Retain operand grouping and first-operand ties. Reuse the SB enhancement and ICON scan/diagnostic helpers. The Kessler fall speed uses fixed 1/8 even when `mu_rain` changes the prefactor. |
| Floating point | gfortran 8.5 `-O0 -ffp-contract=off`. The hard gate uses JAX fp64, SSE4.2, algsimp disabled and the glibc exp hook. The IEEE bank remains intact. A separate x86 MXCSR replay banks the precise FTZ/DAZ output changes. The comparator checks every bit. |
| Budgets | In the smooth branch, trace condensate keeps its species, bounded vapour and cloud changes transfer to rain, and temperature follows the actual vapour change. The flux balance telescopes over the column. A 1% reduction in surface precipitation invalidates the water-closure assertion. |

## Votes

Author / GLM / Codex. Placement inside Kessler was specified by the user.

| Vote | Selection | Votes |
| --- | --- | --- |
| K1 | Existing `kessler` scheme, with strict `escomp` and `icon` variants. Default ESCOMP. | a/a/a |
| K2 | Reachable `iautocon=1` only. | a/a/a |
| K3 | Repository GSAM adjustment before and after the ICON kernel. | a/a/a |
| K4 | ICON namelist inputs and static call flags, following NWP graupel. | a/a/a |
| K5 | Reject non-default fields belonging to the other variant. | a/a/a |
| K6 | Reuse ICON switch families and defaults, bank per-column gaps, verify reverse gradients. | a/a/a |
| K7 | Graupel synthetic columns and ICON's standalone Kessler case, with probtest self-check. | a/a/a |

## Oracle audit

- [build_run.sh](../build_run.sh) reuses the unmodified stage 1 ICON objects and
  driver. The ctypes bridge copies Fortran-order input buffers and verifies
  read-only arguments before banking outputs. The standalone `kessler_1`
  [passed probtest](../banked/probtest_kessler_1.txt). Its wrapper replay
  matches all nine populated fields bitwise. The driver defines `ddt_qr`
  but only writes it under `igscp /= 9` (`microphysics_1mom_driver.f90:531–535`).
  The harness asserts fill values there and separately banks the wrapper's
  actual `ddt_tend_qr`.
- [Results](../banked/oracle_results.txt) cover all ten output arrays and five
  coefficients on all 12 fixtures. Raw IEEE has 24 subnormal `ddt_tend_qr`
  differences on the real input. Compiled ICON replay in XLA's FTZ/DAZ mode
  changes exactly those 24 values and gives a byte-for-byte match. The sparse
  FTZ correction is applied only for the aligned comparison.
- A 1% increase to the hard evaporation rate fails comparison on the base case
  with 9,755 differing output values. The gate's clean control matches every bit.

Reproduce with the supplied CPU/fp64 Python environment. The bank is portable
for validation once generated. Rebuilding requires the stage 1 ICON objects.

```bash
oracle=.physics-validator/icon_oracle/kessler_1mom
build=/burg/glab/users/pg2328/_icon_1mom_build/kessler
bash "$oracle/build_run.sh"
export XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
python "$oracle/port/ftz_control.py" "$build/fixtures" "$build/liboracle.so" "$build" \
    --write "$build/fixtures/icon_input_kessler_1_ftz.npz"
python "$oracle/port/compare_port.py" "$build/fixtures"
python "$oracle/port/compare_port.py" "$build/fixtures" --case base --mutant
```

The mutant command is expected to exit 1. Run `port/smooth_gaps.py FIXTURES OUT`
on the default JAX CPU math path to reproduce the gap bank.

## RULE 5

| Switch family | Hard form | Default | Peak normalized effect |
| --- | --- | --- | --- |
| `presence_width` | Trace removal and cloud/precipitation branch gates | C1 ramp of 1e-9 in the tested mass units | 4.33649016 |
| `limiter_rel_width` | Fortran MIN/MAX, first-operand ties | C1 relative cap, width 0.01 | 0.296981426 |
| `positive_part_rel_width` | Final cloud/vapour floors and rain nonnegativity | C1 donor floors and balanced rain update, width 0.01 | 2.73235321 |
| `comparison_rel_width` | SB threshold and rain log tests | C1 thresholds and a finite-slope fractional-power onset, width 0.01 | 320.644437 |

The four effects compare the default with a single width zeroed. The combined
gap compares the default against the compiled oracle. Both divide by the
maximum absolute oracle value per fixture field with a scale floor of 1e-12,
then take the maximum over fields and levels for each column. Every column
is stored beside `test_icon_kessler.py` and checked at 1e-6 relative and
1e-12 absolute. Threshold-focused columns exercise all four bands. There is no
temperature-dependent switch in the kernel. All four widths zero recover
the literal ICON implementation, including its uncompensated hard floors.

The default water residual peaks at 1.34e-15 kg/m² per step across the bank.
The hard oracle creates up to 2.02e9 kg/m² on the standalone input and 2.18e16
kg/m² in the synthetic 180 s case. The source describes the missing droplet
number normalization directly at `gscp_kessler.f90:432–433`. Bounding the
actual transfer keeps the donor and recipient in balance, while changing the
hard form's rain production. The threshold ramps also change exact trace
zeroing and cloud/evaporation exclusivity. [Water and gap log](../banked/smooth_results.txt)

## UNVOTED DECISIONS

- Followed the graupel adapter's constant-pressure default for `l_cv`. ICON's
  NWP call passes `True`, which is selectable. The optional LHN interface flux
  is exposed through the existing half-level rain flux slot.
- For smooth mode, applied the existing bounded donor/recipient precedent
  to ICON's documented missing cloud-number normalization. The existing
  mixed hard/smooth switch machinery selects the literal formula only when all
  widths are zero. No cloud-number factor was inferred.
- Used a relative comparison band scaled by the existing SB accretion
  transition coefficient at the fractional-power zero endpoint. Kept the
  fixed positive fall speed initialization on the first level, where the
  carry is zero. Positive initialized coefficients keep the carry positive.
- Used the same sparse FTZ replay as cloudice2mom. Added threshold-resolution
  columns and a 1e-12 gap normalization floor for fields whose reference
  magnitude is effectively zero.

## UNCOVERED

- `iautocon=0`, and the Murphy–Koop `ipsat=2` path. Standalone and NWP
  fixtures use the Tetens branch. No Kessler `make_normalized` exists.
- ICON's host saturation adjustment and latent heat nudging assimilation.
  The port exposes flux data and uses the repo GSAM adjustment.
- Fortran debug logging, nonphysical coefficient/geometry inputs, and
  full AMIP integrations or GPU bitwise comparisons.

## Regression audit

[Pytest logs](../banked/pytest_results.txt) record the two ESCOMP pinned
water-excess assertions reproduced with the branch HEAD kernel. All six
ESCOMP outputs match branch HEAD bitwise at 300 s and 1200 s in both the
default and hard-saturation configurations. The eight repository gate
failures also reproduce on base main `8cd2c279d2`. The independent reviews
are pending because Claude Code requires authentication and the GLM endpoint
could not be resolved from the compute node.

## Lane support

| Lane | ICON Kessler |
|---|---|
| Hydrostatic MPAS column loop | Runs |
| FV3-duo column loop | Runs |
| Lat-lon C-grid and Gaussian spectral column loops | Runs |
| Closed standalone FV3-duo (faces, windows and SPMD) | Runs on the existing hydrostatic Kessler-only configuration |
| Compiled cube, lat-lon (including MPI/SPMD), and column-grid pipeline adapter | Runs |
| Standalone spectral PE (sigma, RK or leapfrog) and SPEEDY | Runs |
| Standalone spectral PE (hybrid) | Runs |
| Plane CompressibleEuler/CRM, including RCEMIP, MPI RCE, GATE and LBA | Runs |
| MPAS CompressibleEuler NH (including moist RCEMIP long runner) | Runs |
| Legacy cube nonhydrostatic physics callback | Runs through the factory |
| Direct nonhydrostatic selections in `ModelDriver` (MPAS, Gaussian spectral, plane and ICON without its column adapter) | Raises. The loop in `model_driver.py` lacks native NH state initialization and tendency routing for these selectors. Use the dedicated driver where available. |
| ICON-NH column loop | Runs with the existing ICON interface flux diagnostic enabled for ICON-NH |
| Spectral LES (BOMEX, DYCOMS, RICO) and pseudo-incompressible plane adapter | Runs |
| SCM | Runs |
| SCM RCE campaign API and LES turbulence tuning | Runs via the shared SCM adapter. |
| Coupled `run_coupled.py` | Runs on the applicable host lane. Closed FV3-duo raises because its Kessler-only configuration requires radiation off, which the coupled CLI disallows. |
| Joint learned physics | Raises. `physics_pipeline.py` has no learned ICON Kessler variant. |

### Stage 5 UNVOTED DECISIONS

ICON-NH enables the ICON Kessler interface flux diagnostic (`ldass_lhn=True`) when resolving its microphysics config, following that lane's existing conservation requirement.

## OPEN: needs decision

Joint learned physics needs a separately trained ICON Kessler model.
Closed coupled FV3-duo needs a radiation and surface-exchange contract for
the native Kessler step. Native NH through `ModelDriver` needs its own state
initialization and physics tendency routing.

## PR #2968 review record (stages 1-5, final head cedd30ca53)

Codex lead author; reviewers GLM (glm-5.4) + Claude.
- GLM round 1 (infra diff at 23a48ddd3f): FIX, 7 findings (SCM vs MPAS-only validation; w source via `state.v is None`; model_type "mpas"; cold-start vs restart number-tracer units; kessler_variant only in validate_strict; latitude broadcast/radians; registry count guard). Dispositions checked against the code: F3 and F6 were misreads (GLM agreed), F4 pre-existing on main (logged under open issues), F1/F2/F5/F7 follow existing precedent or are pinned by tests; stage 5 made the lane validation explicit.
- GLM round 2 (cedd30ca53): SHIP, all seven dispositions accepted, no new defects. Non-blocking: pin a test for a CRM load whose slot-9 stamp mismatches (N_s run from an n_inact checkpoint) to confirm slot 9 is refilled from the template.
- Claude (cedd30ca53): SHIP. Read the infra diff (tracers, checkpoint load, lane validation, plane/CRM slot 9, kessler variant dispatch) and the cloudice/graupel refactor; other configurations bitwise unchanged per jobs 11808863 and the stage-2/3/5 main comparisons; all remaining test failures identical on main 8cd2c279d2.
- Gemini tiebreak: not needed (no disputed finding).
- Post-implementation votes W1-W7 (author codex / GLM / Claude; stage-2/3 unvoted decisions): W1 cloudice2mom donor-capacity sharing a/a/a; W2 MPAS dp/g and hybrid omega a/a/a; W3 compiled self-collection constants a/a/a; W4 ICON Kessler smooth default bounds the transfer to available cloud water (ICON's SB autoconversion lacks cloud_num^2, gscp_kessler.f90:432; literal hard form at widths 0) a/a/a; W5 ICON Kessler l_cv default False b/a/a -> a; W6 LHN flux via the half-level slot a/a/a; W7 1e-12 gap floor + FTZ replay a/a/a.
