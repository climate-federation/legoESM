# FV3 / cubed-sphere dycore regression suite — curation manifest

These 57 tests are the curated survivors of a 476-file ralph-loop iteration
corpus that accumulated at `tests/` root during the FV3-faithful cubed-sphere
dycore work. Each was selected as the **single best representative of a distinct
locked numerical invariant**; the other 419 are archived verbatim at
`scripts/tmp/dycore_iter_archive/` (not deleted — recoverable, pending a
follow-up review before final removal).

Two kept files (`iter1032`, `iter962`) import a shared helper from `iter921`;
their import line was repointed from `tests.test_iter921_...` to
`tests.atmosphere.dycore.regression.test_iter921_...` to follow the move (the
only content edit; all other files are byte-verbatim renames).

Run this suite:

```
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest \
  tests/atmosphere/dycore/regression/ -m tier1 -o addopts=""
```

All tests are `tier1`; four are additionally `slow` (skipped by the default
`-m 'not slow'`): `iter962` (~167s), `iter330` (~100s), `iter184` (~95s),
`iter185` (~73s). Full curated set runs green in ~17 min sequential (CPU, x64).

## Kept tests → invariant locked

**Total energy / conservation (kept preferentially)**
- `test_total_energy_nh_iter597.py` — NH total-energy diagnostic positive/finite, grows with KE & T.
- `test_te_correction_iter601.py` — NH TE-conserving correction reduces drift, only adjusts θ′.
- `test_te_drift_iter599.py` — TE-drift diagnostic for BOTH NH and PE paths.

**Dissipative-heating (KE→heat d_con) energy conservation**

**Mass conservation**
- `test_terrain_filter_mass_iter609.py` — terrain del2/del4 filter mass-neutral.

**Angular momentum**
- `test_angular_momentum_iter583.py` — AAM diagnostic finite, solid-body at rest.
- `test_aam_correction_iter588.py` — FV3 consv_am correction zeros amdt (NH).

**Divergence damping**

**Cube-edge imprint (visual-artifact proxy)**

**Smagorinsky viscosity**

**Damping direction**

**Metric-aware d_con**

**PPM / hord transport limiter**
- `test_ppm_overshoot_constraint_iter878.py` — Colella-Woodward 1984 overshoot (subsumes 879/880/881/882).

**A2B interpolation**

**Halo exchange**
- `test_non_square_halo_guard_iter1073.py` — pad_halo_4d/_vector_4d reject non-square data.
- `test_pad_halo_4d_monotone_clip_iter490.py` — monotone_clip removes corner overshoot (subsumes 474/475/491/498/513/514).

**AD-at-rest full toolkit (differentiability)**

**Factory defaults / FV3-faithful config**

**Sponge / Rayleigh / terrain filter**
- `test_terrain_filter_iter606.py` — terrain del2/del4 smooths, preserves constant.

**DCMIP initialization**
- `test_fv3_dcmip16_bc_iter667.py` — DCMIP-16 baroclinic-wave T & p ICs.
- `test_fv3_dcmip16_tc_iter669.py` — DCMIP-16 tropical-cyclone T & p ICs.

**Williamson / production sentinels (end-to-end acceptance)**

## Coverage delta (regression risk)

**Invariants now guarded by a SINGLE test** (if it rots, the invariant is
silently unguarded — replace from the archive rather than dropping):
AAM-correction (NH only), metric-aware d_con numerics, PPM overshoot/reconstruction
fidelity, terrain-filter numerics, terrain-filter mass, Rayleigh friction, DCMIP
baroclinic, DCMIP TC, W5 production, rest-state.

**Deliberately kept as PE+NH pairs** (genuinely two-path invariants):
total energy (597/598), te_correction (601/602), cube-imprint d_con (233/234),
smag_vort cap formula (249/250), full-toolkit AD (184/185).

**Gap — RESOLVED (codex HIGH-2):** the *fortran-fidelity flags-default-OFF*
invariant. Its original guardians (`test_fortran_fidelity_default_flags_iter873.py`,
`test_iter928_fortran_fidelity_gap_markers.py`, `test_fv3_fidelity_flag_set_iter369.py`)
were **source-path-grep sentinels** matching strings in the atmosphere matrix
runner; the restructure moved that runner so the greps broke. They stay archived.
The invariant is now guarded **behaviorally** by `test_fidelity_flags_default_off.py`:
it constructs the actual `CDGridPrimitiveEquationConfig` / `CDGridCompressibleEulerConfig`
and asserts every `use_fv3_*` flag defaults `False` (auto-discovered, so a new
fidelity flag that defaults ON also fails) — robust to layout changes, unlike the
source-grep originals. The faithful-ON side stays pinned by `iter392`.
