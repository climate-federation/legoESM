# MPAS auto → AS83 (#2977)

> **2026-12-27:** the surface-pressure filter's air now carries its enthalpy, kinetic
> and potential energy along, so the filter's work measured below (0.174 W m-2 on the
> day-5 state) is zero by construction, and the wind damping heats the cells it acts
> in.  The numbers below describe the code before that; the probe now checks for zero.

Owner-approved 2026-12-18. Preregistered before measurement.

## Measurement contract

Report the signed area-mean surface-pressure-filter energy work [W m-2]
using the #2832 dry hydrostatic total-energy functional (`dycore_column_energy`,
TRiSK cell kinetic energy), differentiated by JVP. Positive adds energy.
Compare tendencies at pressure-filter scales 0, 0.5 and 1, all other settings
identical. Use production MPAS res6/CAM L32 and production-derived coefficient,
explicit fp64 policy, no mass or energy fixer. Restore the existing
`amip_runs/cam6_suite60/checkpoint_day_0005.npz` state, all stored tracers and
terrain, without initializing physics. This is a day-5 offline sample, not a
climate drift estimate or a restart compatibility certification.

Instrument controls: zero scale must give exact zero; half scale must give
half the work within the existing #2832 tolerances (rtol 1e-12, atol 1e-15).
JVP work must equal the analytic `(cp*T+KE)*d(dp)+phis*dps` rate to those same
tolerances. Air and water semi-discrete rates must close at 1e-12 of gross
filter transport, as in #2832; planted uncompensated tracer tendency must fail.
Finite positive/negative work outside roundoff confirms unresolved energy debt;
zero within roundoff refutes resolved debt for this sample only. No sink added.
Run paired one-step pressure scales 0/1 at production dt (112.5 s), report
energy and water inventory differences without imposing climate-skill gates.
Plot this real checkpoint sample separately from the supplied synthetic census.

## Resolution audit

The shared driver factory resolves MPAS auto once, before model construction.
The per-step, column and compiled consumers receive that model; none re-resolve
vertical form. MPAS production dispatches to `_run_column`; generic compiled
and per-step loops have no distinct MPAS auto policy. The generic low-level
resolver accepts auto only for its lat-lon config; MPAS auto there is rejected,
not resolved to legacy. Direct MPAS config legacy default remains explicit.

## Resolved deck diff

Inventory: 389 committed YAML files; include expansion through the shared
loader. Flat MPAS atmosphere decks with absent form use the driver auto default.
The external inventory JSON records the scanned paths and selected deck rows;
non-atmosphere schemas do not consume this driver resolver.

| Committed deck | Coordinate | Before resolved | After resolved |
|---|---|---|---|
| `config/amip/amip_aug13_control.yaml` | sigma | legacy | as83 |
| `config/amip/amip_aug13_land.yaml` | sigma | legacy | as83 |
| `config/amip/amip_campaign_mpas.yaml` | sigma | legacy | as83 |
| `config/amip/amip_production_l36.yaml` | sigma | legacy | as83 |
| `config/amip/amip_reference_r5_land.yaml` | sigma | legacy | as83 |
| `config/amip/amip_sundqvist_l36.yaml` | sigma | legacy | as83 |

AS83 on MPAS requires a hybrid coordinate. The sigma decks above now hit the
existing AS83 coordinate refusal rather than silently retaining legacy. No
coordinate conversion is introduced; reproducing their old lane requires
explicit `vertical_form: legacy`. This inventory describes selection changes,
not a claim that every historical deck passes current validation.

| Explicit MPAS deck (no selection change) | Resolved before | Resolved after |
|---|---|---|
| `config/amip/amip_canopy_snow_mask_ab.yaml` | as83 | as83 |
| `config/amip/amip_ifs49r1.yaml` | as83 | as83 |
| `config/amip/amip_ifs49r1_enthcons.yaml` | as83 | as83 |
| `config/amip/amip_production.yaml` | as83 | as83 |
| `config/amip/amip_production_boutle_relvar.yaml` | as83 | as83 |
| `config/amip/amip_production_cam6_cirrus.yaml` | as83 | as83 |
| `config/amip/amip_production_cam6_conv_water_rad.yaml` | as83 | as83 |
| `config/amip/amip_production_cam6_rad_specified_nc.yaml` | as83 | as83 |
| `config/amip/amip_production_cam6_snow_rad.yaml` | as83 | as83 |
| `config/amip/amip_production_cam6_subgrid_growth.yaml` | as83 | as83 |
| `config/amip/amip_production_clubb_host_omega.yaml` | as83 | as83 |
| `config/amip/amip_production_clubb_mf.yaml` | as83 | as83 |
| `config/amip/amip_production_dynamics_only_gradient.yaml` | as83 | as83 |
| `config/amip/amip_production_edge_damping.yaml` | as83 | as83 |
| `config/amip/amip_production_emanuel.yaml` | as83 | as83 |
| `config/amip/amip_production_flux_fct.yaml` | as83 | as83 |
| `config/amip/amip_production_fp32_land64_micro64.yaml` | as83 | as83 |
| `config/amip/amip_production_icon_wms.yaml` | as83 | as83 |
| `config/amip/amip_production_kh_pressure.yaml` | as83 | as83 |
| `config/amip/amip_production_mg2_specified_nc_sed.yaml` | as83 | as83 |
| `config/amip/amip_production_positivity_after_zm.yaml` | as83 | as83 |
| `config/amip/amip_production_ppm.yaml` | legacy | legacy |
| `config/amip/amip_production_prognostic_nc.yaml` | as83 | as83 |
| `config/amip/amip_production_saved_mesh.yaml` | as83 | as83 |
| `config/amip/amip_production_seaice_melt_albedo.yaml` | as83 | as83 |
| `config/amip/amip_production_vert4_tracer.yaml` | as83 | as83 |
| `config/esoteric/deepmip_eocene_1x.yaml` | as83 | as83 |
| `config/esoteric/deepmip_eocene_5x.yaml` | as83 | as83 |
| `config/esoteric/em2009_aquaplanet.yaml` | as83 | as83 |
| `config/esoteric/em2009_base.yaml` | as83 | as83 |
| `config/esoteric/em2009_drake.yaml` | as83 | as83 |
| `config/esoteric/em2009_eqpas.yaml` | as83 | as83 |
| `config/esoteric/em2009_ridge.yaml` | as83 | as83 |

## Offline checkpoint result

One day-5 production-grid state, not a climate drift estimate. Evaluation and
checkpoint storage are both float64. The regenerated production mesh has
40962 cells and the coordinate has 32 CAM levels; the checkpoint's stored
(A, B) pair passes the existing restart-coordinate storage guard. Historical
horizontal geometry is not stored in this checkpoint, so this is not a
bitwise reconstruction claim for its original run.

The production coefficient is **1142202595715216 m4 s-1**, pressure scale 1,
terrain reference temperature 300 K. All other production coefficients remain
active in both arms. `production_budget.json` stores the original production
`resolved_config` and the explicit `fixer_overrides` used for both the
tendency census and paired native-model steps: mass, energy and anchoring
fixers OFF, no physics callback. No energy sink was added.

Resolved configuration diff (fields that differ only):

| Field | Shipped production | Filter-off control | Active-filter probe |
|---|---|---|---|
| `fix_mass` | true | false | false |
| `energy_fixer` | true | false | false |
| `nu_del4_ps` (m4 s-1) | 1142202595715216 | 0 | 1142202595715216 |

| Pressure scale | Signed filter work (W m-2) | Air rate (kg m-2 s-1) | Water rate (kg m-2 s-1) |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0.5 | 0.0868503702771271 | -9.15602972e-21 | -5.4174722e-23 |
| 1 | 0.173700740554262 | 1.03653167e-20 | 3.93329998e-23 |

For the paired 112.5 s RK step (scale 1 minus scale 0), the global
area-mean inventory differences are 20.21455574035645 J m-2 energy,
-1.147881789620442e-11 kg m-2 water and 7.275957614183426e-12 kg m-2
dry air. The instantaneous dry-air rate is 1.03259837e-20 kg m-2 s-1.
Air and water tendency closure, analytic/JVP energy agreement, zero-scale
null and half-scale linearity all pass the preregistered checks. Finite-step
inventory differences are reported separately; no water drift rate or
long-run energy trend is inferred from this sample.

### Who pays for this work

The filter runs inside the dynamics window that the production energy fixer
(`energy_fixer: true`) closes, with the same energy functional. The same
paired 112.5 s step, with only `energy_fixer` changed:

| Paired step, scale 1 minus 0 | Fixer off | Fixer on |
|---|---|---|
| Total energy (J m-2) | +20.2146 | -0.00046 |

With the fixer on, the filter's energy is closed globally and redistributed
as a uniform temperature change of -2.0e-6 K per step (cooling, because the
filter adds energy here). It is not returned where the filter acted. With the
fixer off the work is unpaid.

The whole scale-1 step with the fixer on changes dry energy by +210.11 J m-2.
That is not filter work: after the fixer, the positivity stage pays negative
condensate from vapour and releases its latent heat (-210.11 J m-2 of latent
energy). Dry plus latent energy changes by +0.0006 J m-2 with the fixer on and
-339.61 J m-2 with it off. The fixer's whole temperature change for that step
is +3.37e-5 K; the filter accounts for -2.0e-6 K of it.

MPAS paths that run this filter with the fixer off: no committed AMIP, CMIP or
esoteric deck resolves to it off, and serial and MPI production steps both
apply it. It is off for `--no-energy-fixer` runs, for the multi-device sharded
step (which refuses the fixer), and for scripts that build the core's own
config, whose default is off: `scripts/data/generate_mpas_nmc.py`,
`scripts/run/mpas_4dvar_single/common.py`,
`scripts/run/run_baroclinic_wave_benchmark.py`,
`scripts/bench/{bench_mpas_spmd_scaling,run_levante_gpu_scaling}.py`,
`scripts/validate/{level_shard_census,mpas_halo_reach_probe}.py`.

### Sign and step-size reconciliation

The work is `-nu <del2 M, del2 p'> / g`, with M the column static-energy weight
plus terrain potential. Two different fields are correlated, so the sign is
not constrained.

| Sample (W m-2) | Enthalpy | Kinetic | Terrain | Total |
|---|---|---|---|---|
| Day-5 production state | -0.0953 | +0.0007 | +0.2683 | +0.1737 |
| Synthetic, seed 2832 | +0.0079 | 0 | -0.5339 | -0.5260 |

Over 13 noise seeds the synthetic total ranges from -1.09 to +0.55 (6
positive, 7 negative), and it vanishes (5e-15) without pressure noise: the
synthetic sign is one random noise-terrain correlation.

The paired-step rate tends to the instantaneous work as the step shrinks:
0.17968, 0.17686, 0.17532 and 0.17452 W m-2 at 112.5, 56.25, 28.125 and
14.0625 s, against 0.17370. The 3.4 % gap at 112.5 s is first-order in dt.

Six planted violations are detected: revert auto resolution, revert the sigma
refusal, revert auto+PPM refusal, reverse the energy functional's sign, drop
the tracer mass compensation, and omit plot output. The positive real-state
work and negative synthetic AS83 work are distinct samples and coefficients,
not a controlled comparison of model forms.

Provenance:

- Probe: `scripts/validate/mpas_pressure_filter_budget.py`, SHA256
  `67b67ffe05e1ded905fea7e8baa3870081930475c910b43952210b199eeb265c`.
  The fixer, term and step-size rows come from the extended probe, SHA256
  `d6cf4bea21e272dd18a9c5a2d851d05d774e4290f9b6f87abb920044adedfeff`
  (`production_budget_fixer.json`; same rows for the original quantities).
  The 13-seed synthetic spread is `synthetic_terms.json`, from
  `synthetic_terms.py` in the artifact directory.
- Checkpoint: `cam6_suite60/checkpoint_day_0005.npz`, SHA256
  `b2689c38fc83fae0ad52f6fb2d260ecb9cc36e70d163c95e4a2933980ec2c7b3`.
- Mesh area/connectivity digest: `8a59c0daca6ab61553100ddb826d184f11ff3ea9715728b8369f5186b2c5aea3`.
- Registration/base run HEAD: `a96f9b94a4e352fa6796f8c0638a1200e594a44c`; tracked source patch digest
  `f580f05d89e861782239640b25aff31c7f9368eb18a48db335fc5aa7c087d9f1` is archived with `source.patch`.
- Runtime JSON, figure, submission scripts and logs:
  `/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2977/`.
- Synthetic input is the supplied `i2832/pressure_budget.json`,
  not re-estimated or rescaled for this figure.

Reproduce the sample via SLURM with CPU 4, one GPU, the spack OpenMPI library
path, `JAX_PLATFORMS=cpu`, `JAX_ENABLE_X64=1`, and the repository packages on
`PYTHONPATH` (see archived `probe.sbatch`):

```sh
python scripts/validate/mpas_pressure_filter_budget.py \
  --config config/amip/amip_production.yaml \
  --checkpoint /path/to/cam6_suite60/checkpoint_day_0005.npz \
  --output production_budget.json
python scripts/plot/mpas_pressure_filter_budget.py \
  --production production_budget.json --synthetic /path/to/i2832/pressure_budget.json \
  --output pressure_budget.png
```

## Validation receipts

All pytest and plotting runs used SLURM (`bb1596`, GPU partition, one GPU,
four CPUs), CPU JAX, x64, and the spack OpenMPI library path. Separate Python
processes kept the compiler budget bounded. Full logs live in the artifact
directory above.

| Check | Decisive pytest result |
|---|---|
| New auto/form/production-probe/plot regressions | 4 passed |
| Shared component factory | 102 passed |
| Production MPAS deck wiring and real PPM step | 5 passed |
| Lat-lon compatibility | 24 passed |
| Pressure-filter water/air/energy census | 8 passed |
| Full AMIP CLI, final run | 461 passed, 2 skipped |
| Compiled segment integration | 82 passed |
| Core mass/energy variants and JIT/check_grads | 14 passed, 67 deselected |
| Required five CI ratchet files | 614 passed, 1 inherited failure |

The PPM CLI fixture now selects its required `legacy` form explicitly and
asserts refusal of auto+PPM. Reverting the resolver makes that refusal check,
the auto-model check and the sigma-refusal check fail. The energy-sign,
missing-compensation and missing-plot controls each produce one expected
pytest failure. No tolerance or CI baseline was relaxed.

The sole CI failure is the existing inline-coefficient ratchet site
`_bisect_tol = 1.0e-10 if _dt == jnp.float64 else 1.0e-5` in
`packages/ice/legoesm/ice/si3_orca2_state.py`. The exact failing node reproduces
in the clean pinned-main worktree at
`3eb2664b8526d235cc4310c8e8677d50b62a961e` (baseline module path and SHA stamped
in `main_summary.log`; `main_ratchets.log`: `1 failed`). Unrelated main CI
repair is deliberately left to `ci/unit-tests-green`.

Ruff F821/F401 was run on every touched Python file. No F821 or newly
introduced F401 occurs. The two existing unused imports (`TwoLeafCanopyConfig`
in the factory and `RENAMED_CONFIG_KEYS` in driver config) reproduce under the
same Ruff selection in the pinned-main worktree (`ruff_origin_main.log`).

Reviewed by Claude and GLM; the fixer, term and step-size additions by codex
and GLM. Verdicts and votes are in the pull request.
