# MPAS surface-pressure diffusion: retained default and budget debt

Owner-approved ballots B20/B21 (2026-12-16) retain
`mpas_ps_hyperdiff_scale = 1.0` pending current-base fixer-off evidence.
The authoritative `config/amip/amip_production.yaml` explicitly selects that
value. Zero disables pressure diffusion; momentum diffusion is independent.
The coefficient is finite and nonnegative, with no arbitrary upper cap;
non-default values are refused outside hydrostatic MPAS. The scale remains
appended after main's pressure-reference-temperature field.

## Review disposition

The December 11 review of PR 2832 correctly identified stale evidence.
The historical 0.071 mm/day campaign result is **withdrawn as evidence for
this base**, and no longer appears in config comments or CLI help.
`mpas_tracer_tendencies` compensates pressure-filter layer-mass changes with
`dq = -q dB dps / dp`. On a closed mesh the filter has zero net air tendency,
and this compensation gives zero water tendency locally, hence also zero
dry-air tendency. This is a semi-discrete identity, not a finite-step claim.

Energy is still debt: the pressure filter moves mass without a matching
enthalpy / kinetic / surface-potential-energy transfer. With all fixers off,
its signed power per area is

    sum_A [sum_k (c_pd T + KE) dB_k + phis] dps / (g sum_A A).

Positive power adds energy; negative power removes it. No new energy routing
is implemented in this interface unit. Multi-device paths that refuse the
energy fixer therefore retain this known unclosed budget. Retaining 1.0
under B20 does not assert conservation or establish a production magnitude.

The standalone NMC and single-point 4D-Var builders now explicitly refuse
non-default scales instead of silently constructing a scale-1 model. Their
old decks and explicit scale 1 keep their existing behavior. Scaled models
use the shared AMIP factory.

## Current-base instrument and limits

`tests/atmosphere/hydrostatic/unit/test_mpas_ps_del4_dry_air.py` extends the
existing pressure-filter conservation instrument. Its deterministic synthetic
terrain state uses explicit fp64 policy, hybrid L10, MPAS mesh level 3,
seeded pressure / temperature perturbations, scales 0 / 0.5 / 1 and disabled
mass / energy fixers. `PRESSURE_BUDGET` JSON records provenance, signed
semi-discrete air / dry-air / water tendencies, energy power, the isolated
Euler water-product residual, and actual AS83 full-model step differences
relative to scale zero. The full-model differences include nonlinear
responses of the other dynamics terms; they are not isolated filter work.
Neither this short synthetic census nor historical campaign runs establish
production residuals, long-run stability or pressure-noise performance.

The isolated Euler product residual is `dt**2 * sum_A dq * ddp / g` despite
zero continuous water tendency. Actual RK-step water changes are recorded
separately. The budget assertions have planted missing-compensation controls;
the selecting deck, shared-factory wiring and standalone refusal tests have
separate revert controls. Runtime logs live in the campaign's i2832 log
directory; they are not committed model data.

## Synthetic census (2026-12-18; not production)

Model base `26a56ff0ae`, test-source SHA256
`44d48d5c48abfec462e33290af4ff5fb8493e72e499968fc3b8615b7de683c19`,
coefficient at scale 1 = 1e18 m4/s. Same state, geometry and settings in all
arms; only the named scale and vertical form differ. Both fixers are off.

| Scale | Legacy energy power (W/m2) | AS83 energy power (W/m2) |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 0.5 | +16.70310216 | -0.2630072693 |
| 1 | +33.40620432 | -0.5260145386 |

Across the nonzero-scale AS83 arms, absolute semi-discrete air / dry-air /
water residuals are at most 3.18e-20 / 3.19e-20 / 2.91e-23 kg/m2/s;
the tests compare them to the gross acted-on inventory tendency, not a
constant absolute allowance. At scale 1, the isolated Euler water-product
residual is -5.13582173e-9 kg/m2 at 30 s and -1.28395536e-9 at 15 s.
In contrast, actual RK water-inventory differences versus scale zero are
at floating-point inventory resolution (maximum absolute 2.14e-14 kg/m2
across these AS83 arms), so **no physical leakage rate is resolved**.
The full-model scale-1 energy differences are -15.76492453 J/m2 over 30 s
and -7.88703060 J/m2 over 15 s. This confirms energy accounting debt in
this synthetic case and does not estimate its production magnitude.
