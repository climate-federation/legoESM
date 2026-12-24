# ICON CAPE/CIN parcel routines (nwp_cape_parcel) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage B done** (compiled oracle, banked fixtures, hard-form JAX port, bitwise on all fixtures). The smooth
default does not exist yet. The section `## HANDOFF

Branch `feat/icon2-nwp_cape_parcel` (pushed). Stages A and B are done. The port and the comparison as they are now were run at commit
`5b1c0c49f0`, the tests at `40b6a26dc5`; later commits change this file only.

Done in stage B (proof: "Evidence (stage B)")
- `packages/atmosphere/legoesm/atmosphere/physics/icon_cape_parcel.py`: the twelve routines, hard form, 636 of 636 arrays bitwise.
- `port/compare_port.py` (outputs and per-level traces, 27 mutants) and `port/probe_fresh_columns.py` (against the compiled library).
- `tests/atmosphere/test_icon_cape_parcel_oracle.py`: 40 tests; the bitwise one takes 2 minutes, the mutants 3.
- Rule checks: red only for the contract and the parameter spec, which stage C adds, and for one check that is red on main.

Next (stage C, smooth default). Vote the forms and widths first.
1. Switches on model state, by site: the parcel is saturated (LCL); the first guess and the stop of the Newton loop; the sign of the buoyancy (LFC,
   CAPE, CIN); the restart above a capping inversion; the 500 hPa crossing; the 50, 25 and 300 hPa depths and 850 hPa (levels chosen by
   pressure); the nearest levels by pressure (600, 650 hPa); the start level from theta_e; the maximum over start levels; wet bulb >= `wbl`;
   cloud cover > 0.5; the missing values (no LCL, no LFC, CAPE < 1e-8, e <= 0, si < -900); MAX/MIN of rule C11 and the MIN in `fqvs`; the
   guards of `esat_water` and `dewpoint_water`. Heights, `kmoist`, `hhlr` and the flags of the vertical integral are state-independent.
2. Gradient traps found by the reviewers: division before the missing value is selected in `icon_snowfall_limit`; `_moist_adiabat` at saturation
   humidity 1 (theta_e infinite) and on columns that are already done; the square root of the wind speed at calm wind
   (`legoesm.core.profile_metrics` has `safe_sqrt`). An implicit derivative of the converged temperature may be better than one through
   21 updates.
3. The missing values are numbers in the output (-999.9): a smooth blend must not mix them into a real value.
4. Then the contract, the parameter spec (`SPEC_MODULES`, directly after `"legoesm.atmosphere.physics.clouds.config"`), the gap table, the flags in
   `docs/icon_port/schemes/nwp_cape_parcel.json`.

Useful scripts in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cape_parcel/`: `run_b.sh` (moves the job tree, submits commands),
`finish_b.sh` (the verification set of stage B), `unit_mutants.py`.

Reviews: stage A codex SHIP, GLM SHIP; stage B: codex round 1 FIX, fixed, round 2 and GLM pending. Open votes: none. OPEN FOR COORDINATOR: the items of the section above.
