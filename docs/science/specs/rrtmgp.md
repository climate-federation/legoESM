# RRTMGP Faithfulness Audit — Tracking

Goal: `src/.../rrtmgp/` faithful to RTE-RRTMGP (correlated-k gas optics +
two-stream RTE; Pincus et al. 2019, building on the RRTM longwave
correlated-k method of Mlawer et al. 1997),
https://github.com/earth-system-radiation/rte-rrtmgp, fully JAX-
differentiable, mixed-precision-safe, MPI/GPU-scalable.

Compression history: iter-10 / 20 / 30 / 40 / 50 / 60 / 70 / 80 (this file
via `docs/archive/rrtmgp.{original,iter20,…,iter70,iter80}-backup.md`).

Status: **codex-APPROVE at iter-81** — the iter-70→81 RRTMGP surface is
shippable; core faithfulness audit complete (see Status / Deferred).

---

## Initial audit (iter-1, 2026-05-28)

Reviewed `optics/{gas_optics, optics_utils, lookup_*, optics,
optics_base, cloud_optics}.py`, `rte/{two_stream,
monochromatic_two_stream, rte_utils}.py`, `rrtmgp.py` against
upstream Fortran kernels.  **Faithful**: log(p) interp, `+itropo-1`
shift, `kmajor` (n_t, n_p+1, n_eta, n_gpt), tropopause boundary,
`col_mix`, eta interp, Rayleigh, Planck-face geom-mean, `t_planck`.

| ID | Sev | Fix iter |
|---|---|---|
| T-extrap T^4 in planck/major/minor/Rayleigh/pfrac | crit/mod | 1+2 (`_clip_to_table_range`) |
| `where(combined_vmr>0,…)` NaN grad | AD | 1+2/5 (safe-div) |
| σ=1.5 O3 → 10× tropopause | clim | 3 + 3.5 (skewed-Gaussian σ_trop=0.9 σ_strat=1.5, 20 ppb baseline) |
| Hard-coded LW_DIFFUSIVE=1.66 | fidelity | 2 (opt-in via `use_optimal_angle` config) |

---

## AIMIP-#312 silently reverted 3 production fixes (iter-13 → 17)

| Iter | Lost commit | Impact | Restored site |
|---|---|---|---|
| 13 | `0be22f0f` heating-rate sign | T̄ 261→293K/120d | `two_stream.compute_heating_rate` |
| 14 | `59407953` 5 AD-unsafe max-floors | NaN grads 4/5 AMIP | `cloud_optics`, `monochromatic_two_stream` ×4, `two_stream` |
| 15+16 | `4c9591bb` cloud-fraction cf² (2 sites) | -59 to -113 W/m² OSR | `driver/physics_pipeline`, `radiation/integration` |
| 17 | centralised cf-omit | 3rd-site regression impossible | `clouds.cloud_fraction.to_rrtmg_kwargs` |

Iter-59 audit confirms #312 touched ZERO convection/microphysics/BL
files; no analogous losses possible outside radiation footprint.

Codex verdicts: SHIP iter-3 (O3), iter-18 (iter-13→17), iter-40 (cache),
iter-58 (dead-code iter-50→57), iter-69 (tests iter-63→68 — 2 blockers
fixed); iter-79→80 (tests iter-70→78 — needs-attention, 3 medium fixed
across passes); **APPROVE iter-81** (iter-70→81, no material findings).

---

## Iter buckets

### Stratosphere fidelity + optimal LW diffusivity (iter-1 → 9, 19)
`_clip_to_table_range` at every table interp.  Safe-divide for
`combined_vmr` (iter-1+2/5), `vmr_ref_ratio` (iter-9), delta-scaling
+ `combine_optical_properties` (iter-19).  Load `optimal_angle_fit`,
add `_compute_optimal_lw_secant`, opt-in via `use_optimal_angle`
config flag; `precomputed_lw_optical_props` dedups optics call (iter-4).

### Cache integrity (iter-22 → 47)
iter-22 delete dead swirl_jatmos `compute_heating_rate` API (-456 LOC);
iter-32 cache-key bug missing 5 baked fields → stale-solver reuse
(`_hashable` shim); iter-33 drop redundant `atmospheric_state` field;
iter-36+40 `include_clouds` keyed on optics-cache + conditional cloud-table
load; iter-39+42 0-D arrays → value-hash w/ dtype-kind gate; iter-41
cloud-optics None-guard + direct-bypass ValueError; iter-45→48 trim 537 LOC
dead `interpolation.py` + 5 `kernel_ops` + re-exports + F401.

### Dead-code trim (iter-50 → 62)
~1113 LOC dead swirl_jatmos removed (iter-22→62): clear-sky pin (51),
reconstruct_vmr_fields (52), from_config factories (53), AtmosphericStateCfg
+ RadiativeTransfer (54), utils/ (55), interpolate_orig +
evaluate_weighted_lookup (56), `_cache_key` alias (57), #312 audit +
Metal-env skip (59), `recurrent_op_1d{,_scan}` (60), `GrayAtmosphereOptics`
(61), `_shift_up` + Planck clarifier (62).

### Test coverage expansion + LW-aerosol feature (iter-63 → 81)
All in `test_rrtmgp_stratosphere.py` unless noted.  ✅ = codex-approved.

| iter | class / change | invariant pinned |
|---|---|---|
| 63 | TestMixedPrecision | fp32≡fp64 within fp32 round-off (x64-gated); bf16 inputs finite |
| 64 | column-local invariance | `solve(global)[k:k+M] ≡ solve(global[k:k+M])`; with iter-11 perm-inv ⇒ embarrassingly parallel / column |
| 65 | mesosphere AD | grad finite for columns below `p_ref[-1]=1.005 Pa` (log-extrap path) |
| 66 | TestAerosolPath (SW) | AOD=0≡None; aerosol ↓ sfc SW; ∂SW/∂AOD finite<0 |
| 67 | TestEnergyConservation | ∑(hr·dp) ≡ (g/cp)(F_net_TOA−F_net_sfc), combined + LW-only |
| 68 | TestCloudPath | LWP=0≡None; cloud albedo(SW)+greenhouse(LW) signs; ∂F/∂LWP finite |
| 69 | codex review 63→68 | fixed aerosol sfc index→`[0,-1]`; fp32-vs-fp64 x64 skip-guard |
| 70 | TestCloudPath ice | cirrus IWP ↓OLR; ∂OLR/∂IWP finite, col-sum<0 |
| 71 | TestRteRecurrenceScanEquivalence | scan≡for-loop (fwd/rev/AD + lw/sw_transport); `rrtmgp_use_scan` numerically inert (GPU↔CPU) |
| 72 | TestSolverCompilationStability | `solve_columns` under jit compiles 1×/shape; no value-dependent retrace |
| 73 | TestGasVmrOverride | ghg_vmr_override + o3_vmr reach **major+minor** optics (5×CH4↓OLR guards minor path); ∂OLR/∂CO2<0 |
| 74 | TestCloudFractionCoverage | cf linear-OD ×1 (cf=0≡clear, cf=1≡None exact, cf=0.5 monotone), greenhouse/albedo ∂signs |
| 75 | TestSolarSpectralFraction | table-weights≡default; sum-norm invariant; spectral; len-check ValueError; AD |
| 76 | **FEATURE** TestLwAerosolPath | LW aerosol (pure-absorbing ssa=0) added to OD in `solve_lw`, injected before optimal-angle secant; opt-in, byte-identical when unused |
| 77 | TestDeltaScaling | SW cloud delta-Eddington f=ωg²: τ'=(1−f)τ, ω'=ω(1−g²)/(1−f), g'=g/(1+g); conservative ω=1 + isotropic g=0 + AD |
| 78 | TestRayleighScattering | Rayleigh OD≥0; ∝ molecules (exact); spectral 1/λ⁴ (max/min≫10); ∂/∂molecules>0 |
| 79 | codex review 70→78 (needs-attn) | (a) LW aerosol param→`aerosol_absorption_optical_depth_lw` + "absorption NOT extinction" docs; (b) replaced vacuous optimal-angle test |
| 80 | codex re-review | optimal-angle test → white-box capture: spy `_compute_optimal_lw_secant`, assert its Στ grows by exactly the injected aerosol OD per g-point |
| 81 | codex 3rd pass → **APPROVE** | `rrtmgp_radiation()` shim now forwards `aerosol_absorption_optical_depth_lw` + `cloud_fraction` (+ reachability test); no material findings |

Test classes: `TestClipToTableRange`, `TestRelativeAbundanceSafeDiv`,
`TestOutOfRangeTemperature`, `TestMixedPrecision`, `TestOptimalLwSecant`,
`TestStandardO3Profile`, `TestTropopauseBoundary`,
`TestADSafetyAtStratosphereTau`, `TestCloudKwargsHelper`,
`TestHeatingRateSign`, `TestEnergyConservation`, `TestCloudPath`,
`TestAerosolPath`, `TestRteRecurrenceScanEquivalence`,
`TestSolverCompilationStability`, `TestGasVmrOverride`,
`TestCloudFractionCoverage`, `TestSolarSpectralFraction`,
`TestLwAerosolPath`, `TestDeltaScaling`, `TestRayleighScattering`.
`test_radiation.py::{TestRRTMGP,TestColumnShardedRadiation}` — cache-key +
shard-equivalence + iter-13/15 end-to-end pins.

---

## Status (after iter-81 — codex APPROVE)

- ✅ 160 pass + 6 skip (3 Metal-broken + 2 multidevice + 1 fp32-vs-fp64
  x64-gated) — 0 fail.  `test_radiation.py` 68p/5s.
- ✅ AD-safe end-to-end; mixed precision via table-dtype cast; fp32 + bf16
  inputs OK.
- ✅ MPI/GPU: `lax.scan + jax.checkpoint` per g-point; column-permutation +
  column-local invariant; shard-equivalent (default + `use_optimal_angle`).
  Vertical-recurrence GPU path (`use_scan=True`) numerically ≡ CPU for-loop
  for fluxes **and** gradients (iter-71).  `solve_columns` jit
  compilation-stable: 1 compile/shape, no value-retrace (iter-72).
- ✅ Physical signs: cloud albedo(SW)/greenhouse(LW); aerosol ↓ sfc SW,
  scattering aerosol ∂SW/∂AOD<0; cloud-fraction OD scaling ×1 (iter-74);
  delta-Eddington forward-peak removal (iter-77); Rayleigh ∝ air, 1/λ⁴
  (iter-78).
- ✅ Energy conservation: ∑(hr·dp) ≡ (g/cp)(F_net_TOA−F_net_sfc).
- ✅ Gas-VMR overrides faithful (major+minor, `get_vmr` precedence), AD-diff
  (iter-73).  All codex iter-69-Q5 coverage gaps closed (cloud_path_ice 70,
  o3/ghg 73, cloud_fraction 74, solar_spectral_fraction 75).
- ✅ LW aerosol supported (iter-76/79–81): `aerosol_absorption_optical_depth_lw`
  (absorption OD, ssa=0) in `solve_lw` + `rrtmgp_radiation()` shim; opt-in,
  byte-identical when unused, AD-safe, secant sees aerosol τ (pinned).
- ✅ ~1113 LOC dead swirl_jatmos code removed (iter-22→62).

## Deferred

- Default-enable `use_optimal_angle=True` — blocked on upstream RFMIP
  reference-flux validation data (iter-29 gating sharded test exists).
- 3-D driver lacks an LW-aerosol data source: `physics_pipeline` sources SW
  `aerosol_od_col` + `cloud_fraction` but not LW AOD; auto-sourcing it
  (config/state field, symmetric to SW) is future work — the path is
  reachable via the public API/shim.
- LW aerosol scattering (ssa/asymmetry inputs) + per-band/species optical-
  property table (only the pure-absorbing ssa=0 limit is wired).

## References

- Mlawer, E. J., Taubman, S. J., Brown, P. D., Iacono, M. J. & Clough, S. A., 1997: Radiative transfer for inhomogeneous atmospheres: RRTM, a validated correlated-k model for the longwave. *Journal of Geophysical Research*, 102, 16663–16682.
- Pincus, R., Mlawer, E. J. & Delamere, J. S., 2019: Balancing accuracy, efficiency, and flexibility in radiation calculations for dynamical models. *Journal of Advances in Modeling Earth Systems*, 11, 3074–3089.

---

## Numerical audit against latest RTE+RRTMGP (2026-11-05)

Oracle: unpatched rte-rrtmgp d4b3c51 (after v1.9.3), gfortran -O2, double precision,
rrtmgp-data 8ba21ca, 100 RFMIP columns, identical inputs.  Harness and provenance:
`scripts/validate/oracle/rrtmgp_faithfulness/`.  Max over columns and levels, W/m2.

| Quantity | Before | After, float64 | After, float32 |
|---|---|---|---|
| Gas tables | identical numerically (85 of 85 variables) | | |
| Gas tau, ssa, layer and surface Planck | 2e-13 relative | same | |
| Level Planck source | 0.023; floor bound 4.7% of cells | 2e-13 relative | |
| Solar weights | 1.6% per g-point | 0 | |
| Clear SW, all sun angles | 0.63 | 1.4e-11 | 7.7e-4 |
| Clear SW heating, K/day | 0.57 | 3e-11 | 5e-3 |
| Clear LW, against RTE's standard solver | 0.098 | 2.6e-12 | 3.0e-4 |
| Clear LW heating, K/day | 0.15 | 3e-11 | 1e-2 |

Fixed: LW layer sources, diffuse and direct R/T (closed non-cancelling forms from
jax-rrtmgp; no optical-depth cutoff, no k floor in the diffuse branch, no ssa floor,
resonance handled analytically), level-source floor, top level source, slant-path
floor (`sqrt(eps)`), default solar spectrum.

Upstream defect: the default-kernel `lw_solver_2stream` passes `lev_source` to
`lw_source_2str` without the g-point index (`mo_rte_solver_kernels.F90:422`), so every
g-point uses g-point 1's level source (clear-sky surface LW down 247 instead of 428
W/m2).  Present since the original import.  The oracle driver calls the solver one
g-point at a time.

KNOWN DIFFERENCES, kept:
- LW layer source (2026-12-25): each beam uses the slope from the layer's own Planck value
  to the face it leaves through, as RTE's standard solver `lw_source_noscat` and CAM6's
  RRTMG do.  RTE's two-stream solver goes straight from face to face, so a surface warmer
  than the air made the lowest layer emit too much: -0.92 K/day against 16 thinner layers
  (160 clear July ocean columns), now -0.39, CAM6's code -0.43.  With scattering RTE has
  no solver that keeps the layer value, so all-sky LW differs from RTE's two-stream by up
  to 8.3 W/m2 at a surface much warmer than the air (rms 0.3 to 0.4).
- LW sources for tau <= 1e-8: RTE zero, ours exact.  RTE's formula also loses up to
  1.2e-2 W/m2 per layer to rounding near thin conservative layers; ours is within
  3.4e-12 of 60-digit arithmetic (`tests/unit/test_two_stream_exact_forms.py`).
- Adding reciprocal guard `1/(1 - R A)`: fires only if R A rounds to 1.
- Cloud-optics thresholds (1e-6): residual 1.3e-4 W/m2 with upstream tables.
- LW level temperature follows CAM6 (`cam_interface_temperature`); upstream's own
  reconstruction differs by up to 12 W/m2 in surface LW down.  Host choice.
- Constants g, M_d, M_w: 4e-5 W/m2.
- Out-of-range T, p: RTE refuses them; ours clips to the table.
- Float32 direct beam at ssa = 1 exactly: k is floored at sqrt(eps), leaving false
  absorptance that grows with g.  Worst layer of a tau up to 2000, mu 0.05-1 sweep:
  3.8e-4 at g = 0.5, 6.4e-4 at 0.7, 1.9e-3 at 0.9, 1.8e-2 at 0.99, 0.18 at g = 1.
  Delta scaling holds cloud g at g/(1+g) <= 0.5, so 3.8e-4 bounds gas-plus-cloud
  optics without aerosols.  Aerosol g is not delta scaled and mixes in by scattering
  weight, so aerosol layers rounding to ssa = 1 can reach the larger values.
  Lower floors are worse (0.01 to 0.95, measured).
  Float64: 8e-9.

Gas optics run once for all g-points before the spectral loop (jax-rrtmgp 537d97e):
g-point-independent interpolation once per cell, row gathers over the g-point axis.
Against the former per-g-point lookup, 4096 columns, 32 layers, float32, clouds, A100,
16 g-points per block: forward 65.1 to 32.3 ms, gradient 221.7 to 95.9 ms, peak 2.17
to 1.70 GB, compile 10 to 42 s.  CPU node, 2048 columns, one g-point at a time: 4254
to 1227 ms.  Stage by stage the two agreed to 1e-12 relative (float64) before the old
path was removed.
Whole model, production deck, MPAS res 6 L32, 4 A100s, 2 days, one pair of runs: steady
segments 358 and 368 s before, 356 and 362 s after, about 1%, because radiation runs
hourly and is a small share of the step.  Start-up grew about 110 s, so a 2-day run took
1117 s against 997 s.  The gain is in radiation-heavy uses, not production GPU throughput.

The ecRad IFS lane takes these gas optics too (user 2026-11-06; RRTMG deleted):
`ecrad_ifs/gas_optics.py`, tables g128/g112.  ecRad's solvers, cloud optics and McICA
stay and keep their 49r1 Fortran tests; the lane no longer matches 49r1 end to end.
Cloud optics stay on RRTMG bands: LW index to index, SW band b to (b - 1) mod 14.
Clear-sky gap to the RRTMGP solve, worst of 20 columns: LW 3.6 up, 4.4 down near the
surface, 0.6 at TOA; SW 0.71 up, 0.85 down (W/m2).  On these columns it is predominantly
inputs: co and no2, which the lane never carries, with halocarbons this test leaves zero
(not separated); then CAM's level temperature against IFS's.  With those and gravity
matched: 0.02 LW, 0.002 SW.  ecRad's solvers against RTE on the same gas optics: 5e-4 LW,
4e-7 SW (`scripts/validate/oracle/rrtmgp_faithfulness/ifs_gap_attribution.py`).

Cloud tables are upstream's `rrtmgp-clouds-{lw,sw}-bnd.nc`, byte-identical to
rrtmgp-data v1.9.2 and pinned by `test_rrtmgp_cloud_optics_oracle.py`.

Against upstream's default longwave solver only the angle is left in clear sky: secant
1.66 against 1.64.  The former gap (OLR 0.46, surface down 4.5 W/m2, heating 1.07 K/day
rms) was the layer source above.
