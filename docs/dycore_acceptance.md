# Dycore acceptance gate

No dycore is accepted unless it passes the atmosphere test matrix and its
fp64 mass and energy conservation budgets. The gate has three tiers.

| tier | what | where | when |
|---|---|---|---|
| 1 | registry exhaustiveness, fp64 conservation probes vs budgets, budget ratchet vs base, gate self-tests | `tests/dycore_gate/` | every PR, merge queue, main, nightly (`dycore-gate` job, ~6 min) |
| 2 | full `--quick` atmosphere matrix per grid, strictly validated | `scripts/matrix/dycore_gate.py` | nightly, manual, every merge group and push to main, PRs unless only prose/images changed |
| 3 | protection | `.github/CODEOWNERS` | always |

## Tier 1

- **Registry** (`tests/dycore_gate/registry.py`). Every public class with a callable
  `step()` under `legoesm.atmosphere.dynamics.gcm` or `legoesm.ocean.dynamics` needs
  an entry. So does every solver in the driver's supported table, the solver
  catalogue (`legoesm.supported_matrix`), and every `*Model(` the driver builds.
  Every symbol those sources import from the atmosphere or ocean packages
  also needs one, so aliases are resolved. Each entry is one of:
  - `GATED`: lists its probes and its matrix grid. A core the matrix does not
    run needs a `no_matrix` reason; the set of these is frozen.
  - `EXEMPT`: one of `tracer_only`, `ml_emulator`, `wrapper` (whose step goes
    through an already-GATED core) or `external_adapter`, with a reason. The
    set of exemptions is frozen (`FROZEN_EXEMPT`).
- **Probes** (`scripts/matrix/conservation_probes.py`, CLI
  `scripts/matrix/check_conservation_all.py`).
  - Each probe runs a short fp64 integration with every fixer off.
  - It reports the solver class and variant it actually stepped. The step
    must be a bound method of that class, or for the cube shallow-water lane
    the closure's own function.
  - It reports the MAX |relative drift| of mass and energy over all steps. A
    NaN latches, and a step that leaves the state unchanged fails.
  - Where the matrix has an energy diagnostic for that core, the probe reuses it.
  - Ocean probes check heat and salt content separately, so their errors
    cannot cancel.
  - Each probe labels its energy diagnostic. `exact` is gated as a
    conservation claim. `proxy` is gated only as a regression tripwire. `none`
    is not gated.
- **Budgets** (`tests/dycore_gate/budgets.json`).
  - `legacy`: a core that existed on 2026-12-01. The limit is the measured max
    × 1.25, rounded up to 2 significant digits, with a 1e-13 round-off floor.
    The limits are frozen in `test_budget_freeze.py`, together with the
    solver and variant they were measured on, and may only decrease. A probe
    that now steps a different core loses the legacy allowance.
  - `target`: every new core. Mass ≤ 1e-12. Energy uses a scheme-specific
    limit ≤ 1e-8 with an `exact` diagnostic and needs a `source_sink`
    statement accounting for any dissipation or forcing.
  - No budget may exceed 1e-5.
  - **Ratchet:** in CI, no limit in `budgets.json` or the manifest may loosen
    against the base commit. This covers raising a limit, removing a case,
    adding a SKIP or range waiver, dropping an artifact, and weakening the
    energy diagnostic.

## Tier 2

`dycore_gate.py` runs the quick matrix into a fresh directory and fails on any
of these:
- a timeout, a nonzero exit, or a stale summary;
- a case that is not PASS, unless it is an allow-listed SKIP whose note
  matches exactly (an allow-listed case that starts passing must be
  registered);
- a missing, extra or duplicate case, or a changed resolution;
- a missing artifact or a non-finite value, in either snapshot form or the
  mean series;
- a physical-range FAIL the baseline did not already show (field-level
  waivers);
- a conservation series with the wrong sample count or end time,
  non-increasing times, or no budget;
- mass or energy drift above the per-case budget in
  `tests/dycore_gate/matrix_manifest.json`.

The per-case budgets apply the same legacy rule, floored at 1e-12, which is the
resolution of the matrix CSV. Energy rows of forced or dissipative cases
(Held-Suarez, W5, modons, AMIP) freeze the run's energy change and are not
conservation claims.

The cube has 4 allow-listed SKIPs, because the matrix has no FV3 duo adapter
for them:
- AMIP;
- nonhydrostatic DCMIP 2025 TC1, TC2 and TC3.

## Adding a new dycore

1. Add a probe to `conservation_probes.py`. Use fp64, all fixers off, the
   core's own mass and total-energy integrals, and report `solver_id(model)`.
2. Register it as `GATED` in `registry.py`, listing the probe, the variant and
   the matrix grid.
3. Add a `kind: "target"` budget to `budgets.json`, with
   `energy_diagnostic: "exact"` and a `source_sink` note.
4. Atmosphere: wire the core into `run_atmosphere_test_matrix.py` for its
   grid. Run tier 2, then commit its cases and budgets to the manifest using
   `dycore_gate.build_grid_entry`.
5. Open the PR. Code owners review every gate file.

## Run locally

```bash
export PYTHONPATH=$PWD:$(ls -d $PWD/packages/*/ | tr '\n' ':') JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m pytest tests/dycore_gate/ -q                       # tier 1
python scripts/matrix/check_conservation_all.py              # probe table
python -m scripts.matrix.dycore_gate --grid latlon --output /tmp/gate_latlon   # tier 2 (1-3 h)
python -m scripts.matrix.dycore_gate --grid latlon --validate-only /tmp/gate_latlon
```

## Runner capacity (NOT verified)

The quick matrix takes 1–3 h per grid on a 16-core workstation. GitHub-hosted
public runners have 4 vCPU, 16 GB and a 6 h job limit. Tier 2 therefore runs on
`vars.DYCORE_GATE_RUNNER`, which defaults to `ubuntu-latest`. Point that
variable at a larger or self-hosted runner before making the tier-2 jobs
required.

## Recommended branch protection (not applied by this change)

On `main`:
- Required status checks: `dycore-gate` and `dycore-gate-matrix-verdict`.
  These depend on the per-grid jobs `dycore-gate-matrix (<grid>)`.
- Require review from Code Owners.
- Include administrators.
- No bypass list.

Make `dycore-gate-matrix-verdict` the required tier-2 check, not the
per-grid jobs: GitHub counts a skipped job as passing. The verdict fails if
the classifier fails, or if tier 2 was needed and any grid did not succeed.

## Known debt (open)

- Legacy cube shallow-water cores, with fixers off:
  - CDGrid loses about 3e-7 of its mass over 20 steps;
  - Edge loses about 4e-8.
  Both have 25 C-D corner metrics stuck at fp32.
- The spectral ocean is probed as an aquaplanet. With land it drifts about 4e-5
  (Gibbs ringing, issue #99), which is above the ceiling.
- The NH energy of the spectral and MPAS probes is an approximate proxy:
  temperature comes from the reference Exner function. The FV3 NH probe uses
  the hydrostatic energy form.
- The FESOM adapter has no probe: it needs `fesom_jax`, which is not
  installed (EXEMPT `external_adapter`).
- The plane NH core loses 2.9e-6 of its mass over 10 s with the fixer off;
  the driver runs it with the fixer on. Its energy is not gated: there is no
  valid plane energy diagnostic.
- The column wrappers step their core through its internal operator-split
  implementation plus physics. The lane's own conservation is not probed.
- NH energy conservation is UNMET. Proxies only.
- The ocean probes start from rest, so transport paths are barely exercised.
- The FV3 duo NH arm has no matrix coverage (it is SKIPped).
- Ocean cores have no tier-2 matrix. The ocean matrix is not gated.
- The matrix summary records no solver identity, so tier 2 ties cores to a
  grid through the registry's `matrix_grid`.
