# PR 3516: regression attribution and default-form checks

The failing expectations describe the former centred form. Production numerics
and defaults are unchanged by this repair. The 20-substep sound check and the
four positive-energy inequalities remain, explicitly on centred theta. New
checks cover finite growth and public refusal on the default's disturbed flow,
and its negative, smaller absolute one-step energy error. No tolerance changed.

## Provenance and controls

Protocol: `transport_3516_plan.md`, registered in 0d273366b0, corrected after
independent instrument reviews in 7418b3eb90 **before execution**. Measurements:
`test_spectral_nh_transport_limits_3516.py` at 7418b3eb90; worker logs
`nh3516M2.1.out` (30373461) and `nh3516M2.2.out` (30376686). Float64 policy,
CPU, no mass fixer, no energy fixer. Balanced runs have sponge, sound damping
and hyperdiffusion zero. Each log records the resolved config, revision and
source location. Six acoustic scans and twelve integrator/path/transport
combinations; 60 energy records including the half-step checks.

Original-file controls use b369de6348 with exactly one alteration each:
`nh3516C2`: centred default; `nh3516H2`: remove only the added heat increment.
Both original files pass with centred (13 and 32 passed). Removing heat makes
the sound file pass (13), but the energy inequalities still fail (28 passed,
4 failed). Those failures are required controls, not acceptance failures.

## A. Stable step and the NaN

T10, 20 levels, dry flat rest plus the test's alternating vertical velocity,
amplitude 1e-3 m/s. The registered finite-horizon boundary uses the maximum
amplitude over 2000 substeps, bounded by 1000 times the true initial amplitude.
It is not a theorem about arbitrary amplitudes or arbitrarily long runs.

| Sound filter | Centred boundary [s] | Upwind3 + heat [s] | Upwind3, no heat [s] |
|---|---:|---:|---:|
| 0.1 | 5.535725–5.536338 | 5.561459–5.562071 | 5.561459–5.562071 |
| 0 | 6.099407–6.100020 | 6.125141–6.125753 | 6.125141–6.125753 |

There is **no shrink**: the lower endpoints rise by 0.46% (filtered) and 0.42%
(unfiltered). The filtered refusal bound remains 5.183870 s, below both
measured boundaries. At its corresponding 51.838698 s macro step, the smallest
boundary-derived minimum integer substep count remains 10 for both forms (9 exceeds both measured
boundaries). With the filter disabled the existing public contract has no
sound-step refusal; this lane does not change it.

At the deliberately unsafe Courant number, the first nonfinite norm is at
substep 28 (centred), 18 (upwind3 + heat), and 54 (upwind3 without heat).
Thus the heat return causes the earlier NaN in the private unchecked loop,
**not** a reduction of the stable step. At sample 12 the default remains finite
and its log amplification since sample 1 is 6.1800, already above the unchanged
threshold 5. The public model refuses excessive steps before advancing; its
below-limit check now advances this nonzero wave rather than only exact rest.
There is no reason from A to lower its existing filtered guard.

## B. Signed first-step energy is not an integrator selection rule

Original assertion rates, SSP / WS [W/m²], T10, 10 levels, 12 substeps:

| dt [s] | Vertical | Centred | Upwind3, no heat | Upwind3 + heat |
|---|---|---:|---:|---:|
| 5 | explicit | +9.27671 / +6.00354 | −0.25915 / −0.13367 | −0.17499 / −0.10339 |
| 5 | implicit | +9.03874 / +5.92254 | −0.25586 / −0.13226 | −0.16835 / −0.10163 |
| 2.5 | explicit | +5.59450 / +3.08578 | −0.15727 / −0.07165 | −0.12816 / −0.05899 |
| 2.5 | implicit | +5.55268 / +3.07516 | −0.15605 / −0.07137 | −0.12680 / −0.05872 |

The sign and signed order change with the **transport**, even without heat.
Heat does not cause these four failures. The old positive-gain check remains
correct for centred theta; the new default check uses absolute error and also
asserts both rates are negative. The matched long-run instrument reproduces
the old rates within 3e-5 W/m²; JIT reduction/fusion round-off is the inferred,
not independently isolated, explanation. One float64 ulp
of total energy corresponds to 1.05e-7 W/m² at dt=5 s.

Mean total-energy drift over **7200 s**, dt=5 s, SSP / WS [W/m²]:

| Form | Explicit vertical | Implicit vertical |
|---|---:|---:|
| centred | +0.040508 / +0.005397 | +0.040505 / −0.049752 |
| upwind3, no heat | +0.003025 / −0.318966 | +0.003080 / −0.250302 |
| upwind3 + heat | +0.013434 / −0.004449 | +0.013428 / −0.002814 |

Without heat, SSP has the smaller two-hour absolute energy drift. With heat,
WS does, on both vertical paths: heat changes the **long-run** energy ranking.
This is not a universal advantage: the centred implicit arm ranks SSP better
at two hours, and at 600 s the centred explicit arm also ranks SSP better
(+0.329443 versus +0.507006 W/m²). The half-step checks are retained in the
logs; no selection is made from the first-step signed inequality.

The existing energy diagnostic squares the vertically averaged w. Using
interface-averaged vertical kinetic energy changes the default's explicit
first-step rates to −0.120645 / −0.008447 W/m², and two-hour rates to
+0.013434 / −0.004385 W/m². The corresponding implicit two-hour rates are
+0.013428 / −0.002811 W/m². The long-run ranking survives this quadrature check.
Full total energy is still not conserved; this is the existing #3514 debt.
The largest relative dry-mass residual across the measured long runs is
2.23e-15 (rounded upward), with the fixer off.

## Decision and limits

The #2823 history and PR #3354 explicitly kept SSP as default because WS failed
earlier over mountains without the filter, while adding the filter worsened
short-term balanced-flow accuracy. The one-step inequality was not the deciding
reason. These measurements do not justify moving the integrator default.

Codex's recommendation is to retain this head's upwind3 and SSP defaults. These
failures supply no reason to reverse the theta default: its measured stable
step increases, and the negative first-step energy sign is not heat corruption.
They do not waive PR 3516's separately agreed TC1, TC3, coupled-grid and 24-hour
gap-flow gates. Those production cases are not verified by this lane. No GPU,
production campaign, default change or external publication was made here.

## Local budget and review dispositions

The new dry upwind-work budget measures a maximum exchange of
1679.7510707060055 W/m² and a maximum closure residual of
3.410605131648481e-13 W/m² (relative 2.0304229544053757e-16). It separately
checks that the calculated heat increment reaches the actual theta update.
This is a tendency budget, not exact conservation of a finite nonlinear step.

The sound file now explicitly imports the autouse float64 precision-policy
fixture; enabling JAX x64 alone does not set that policy. The measurement
fixture restores policy and clears caches in finally, including on a failed
ablation-control assertion. The relatively heavy measurement file is an
intentional committed validation lane; its full balanced arm took 765 s on CPU.

Refuted review claim: 0.013 W/m² compares sound-loop against stage-held columns;
9.27671 / 6.00354 compares SSP against WS, both using the sound-loop split.
The centred control's existing split test measures 0.012627857631793304 W/m².
The reviewer withdrew the blocking claim after seeing that source and log.
The negative first-step checks intentionally pin the current signed error;
a future energy-conservation repair should remeasure them rather than allow
an equally large positive source to pass silently.

## Final verification and remaining guard debt

The requested regression repair is complete. Production executable numerics
and both defaults are unchanged. Final acceptance logs are `nh3516final` on
5acbbc93d8; the later production-file edits are docstring-only. The measurement
fixture cleanup and local budget/plot checks were repeated on e380828370.

| Check | Pytest result |
|---|---:|
| sound damping file | 14 passed |
| full-split file, including all eight energy cases | 36 passed |
| theta transport file | 31 passed |
| registered stability / balanced measurements | 6 / 6 passed |
| final fixture cleanup checks | 2 passed |
| final local heat-budget and plot unit checks | 2 passed |
| actual figure rendered from all 66 measured records | 1 passed |
| planted missing heat increment | 1 failed, at the intended update assertion |

The planted defect omits a maximum 0.00280562 K heat increment; 168 of 192
cells fail the new wiring assertion. This proves that merely calculating the
heat without accumulating it cannot pass the control. The local energy
closure alone is not used as evidence that the increment was applied.

All top-level repository tests, plus the parameter reachability and bound
checks, were run in separate CPU batches: **21,118 passed, 3,379 skipped,
6 failed**. The global guard gate therefore remains **unmet**. All six
failures were then reproduced on untouched main 52d95cec4f in the same worker
environment, with the same failing assertions/errors:

| Guard | Main-baseline result and cause |
|---|---|
| sigma-pressure guard | 317 passed, 1 failed: stale diagnostic allowlist positions 850 and 857 |
| inline-import guard | 90 passed, 1 failed: multilayer_land has one inline import, budget zero |
| public surface | 4 passed, 1 failed: installed legoesm distribution metadata missing |
| cold device imports | 3 failed: subprocesses cannot import legoesm with their stripped environment |

Baseline logs are `nh3516verify.baseline`, `.inline`, `.public`, and `.device`.
The metadata and stripped-environment failures do not verify their intended
installation/circular-import contracts; those checks remain unverified here.
No allowlist, import budget, tolerance, fixture or installation was changed to
hide these unrelated failures. The coordinator must disposition this existing
repository/environment debt before treating the overall guard gate as green.

Both independent reviewers approved the implementation and claims on
e380828370 and voted to retain upwind3 and SSP. A blocking numerical objection
was checked and withdrawn, as recorded above. The only subsequent change is
this verification record. Code approval does not clear the unmet global guard
gate or the separate production cases listed under Decision and limits.
