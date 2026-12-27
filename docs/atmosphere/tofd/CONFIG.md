# CAM6 Beljaars TOFD configuration and data

Production remains off: `ExperimentConfig.tofd_beljaars=False` and
`PhysicsConfig.tofd_beljaars=False`. Owner-approved B27 (2026-12-16) retains off pending review/budget
dispositions and production-context evaluation. An opt-in deck is
`config/amip/amip_tofd_beljaars.yaml`; production explicitly selects off in
`config/amip/amip_production.yaml`. No prognostic variable/carry was added. CLI: `--tofd-beljaars` /
`--no-tofd-beljaars`, `--tofd-sgh30-file`, `--tofd-sgh30-sha256`,
`--tofd-wind-width-ms`. Runtime/resolved JSON keeps a typed `tofd` dictionary
(`TOFDParameters`, including `wind_width_ms`), plus path, SHA and enable fields.
The asset carries the remap method, pinned CAM/source hash and mesh fingerprint.
`__param_spec__` marks the fit coefficients as pinned empirical constants and
the wind width as voted numerics, rather than inventing calibration bounds.

SGH30 asset (metres, all MPAS cells, no coastal renormalization): file
`sgh30_cam_a03b84b7c4_3cb2681492683e4aa31019a95b04240b52d1c65b111c0fdb94edf0202c3a15f1_bilinear_variance.nc`,
identified by the asset SHA256 below. It is not committed to the repository
and is staged with its source and checksum sidecars at the project home
`/work/bb1596/b381103/diffESM/shared_assets/orography/cam6/` (B28).
Link that directory to `data/orography/cam6` relative to the run directory
when that path is absent, or pass `--tofd-sgh30-file` with the shared file.
The deck remains portable and the checksum is enforced at setup.
See the reproducible staging recipe below; no personal source location is required.

* Asset SHA256: `525f93a717ba618ed1f659f370b2e7b56eceab66ed0449cdc6d869e3a13be327`.
* Mesh SHA256: `3cb2681492683e4aa31019a95b04240b52d1c65b111c0fdb94edf0202c3a15f1`.
* Original source SHA256: `52eeed85b744338998987c01dbf84419c505023233fb1232db5a4b45a437924b`.
* CAM commit: `a03b84b7c4e34f965b115686f22a043b85739e56`.
* Method: `periodic_polar_bilinear_on_variance`, the existing topography
  interpolator applied to SGH30 squared, then square root; no new threshold.

The source is copied unchanged beside the asset with a SHA sidecar. The
builder and loader are public extensions of `legoesm.grids.topography`.
The fingerprint covers fp64 geometry, topology and ordering; IDs and coordinates
must agree exactly. Reduced-precision/different meshes fail, never interpolate
again. MPI validates against the global mesh, then slices `partition.local_cells`.
The unrelated GWD SSO file remains separate. Enabled runs refuse absent,
wrong-checksum, malformed or mismatched data. Disabled runs need no asset.

Application: once per completed physics interval, after macmic, before
radiation/GWD (including N=1). The default-off N=1 path remains the original
parallel split. Enabled N=1 preserves its parallel pre/sub calculation before
TOFD. CLOUDSC's incompatible prior-state turbulence split is explicitly refused.
The native R->P->R step is horizontally coupled: fresh intermediate halos and
cell/edge increments use the existing AD-safe exchanges. Thus no column-local
claim is made. MPI parity tests cover 2 and 4 ranks, native corrupted halos and
production model-step effects with prognostic CLUBB at N=1/2.

`tauu_tofd/tauv_tofd [Pa]` are surface gain from actual native reconstructed
momentum removal, exported as a solid-Earth sink, never reapplied to the bottom
boundary or sent to ocean. Canopy stress is retained. `tofd_ke_heat [W/m2]`
returns the exact native KE work through energy-adjoint allocation. A cell's
`tofd_energy_residual [W/m2]` is conservative horizontal energy transfer; its
area-weighted global sum closes to roundoff. Local heating need not equal the
local Ringler KE difference. `drag_tofd` is CAM's signed negative rate; profiles
`du/dv/dT_tofd` are applied cell tendencies. Separate CAM old-wind atmospheric
stress and intended source stress are never labeled as the applied exchange.
Scalar budget/stress diagnostics flow through both native surface export paths;
profiles are available on the physics tendency and offline NPZs.

Review dispositions (PR #2828, 2026-12-11):

* Fixed-pressure intermediate state: TOFD diagnoses layer masses before the
  host applies the physics water-mass exchange. Its isolated native KE budget
  closes at those masses; this does not certify moist full-host closure.
  The moist-host residual magnitude remains **UNMEASURED**; the earlier order
  estimate is not a measurement and is not an acceptance result.
* Heat convention: the returned heat is `work / c_pd`, the dry heat capacity
  the shared `ke_dissipation_heating` uses, so the budget closes in
  `c_pd T + KE`. In a budget with a moist heat capacity `c_p(q)` the same `dT`
  carries `c_p(q)/c_pd` times the kinetic energy removed. That excess is
  **UNMEASURED** here and blocks turning the drag on by default.
* At macmic N=1, enabling TOFD also moves radiation/GWD from the parallel
  start state onto the sequential post-macmic/TOFD state. An N=1 on/off pair
  therefore does not isolate drag. The sequencing test covers N=1 and N=2;
  no production-context evaluation is claimed by this unit.
* The port order is macmic -> TOFD -> radiation -> GWD. It is **not CAM order**:
  pinned CAM `physpkg.F90:1057,1163` calls tphysbc before tphysac;
  radiation is at `:2272`, vertical diffusion at `:1434`, GWD at `:1498`;
  `vertical_diffusion.F90:943` calls Beljaars. Thus CAM radiation precedes
  Beljaars, while the port's radiation can see its heat on the same call.
  This unit corrects the claim and leaves the existing split explicit.
* Isolated backward Euler versus CAM's coupled PBL/residual solve remains
  **UNMEASURED** in magnitude. A synthetic diffusion comparison would not
  certify the active CAM solve; this remains a default-promotion blocker.
* The claim that no CAM transcription test exists was refuted: the existing
  hard-limit oracle includes CAM's factor five, per-case smoothing gaps and
  gradient checks. These tests are retained without changing tolerances.

Known differences: differentiable wind width 0.1 m/s (zero recovers CAM);
isolated backward Euler without the rest of CAM's residual diffusion/ksrfmin;
MPAS projection and energy-adjoint spatial allocation; FV variance remapped
rather than native sub-3km MPAS terrain. Per-column maximum default rate gaps
for the three CAM oracle columns are 1.9005612801565675e-8,
5.251469587525394e-8, 8.856313448465762e-8 s^-1 (Slurm 29171614).
Offline comparison uses instantaneous day30/day210 checkpoints, not monthly
means or an equilibrated response. Detailed receipts live in the requested
`tuning_strategy/virtual_T/tofd/impl/` directory.


## Reproducible source/build and shared staging

The shared copy includes the original source and `.sha256` sidecars. Verify
both sidecars from the shared directory with `sha256sum -c *.sha256` before
linking it. Enabled setup also rechecks the asset and exact mesh identity.
For a clean rebuild, download the source to a new directory (do not overwrite
an existing project file):

```bash
mkdir -p data/tofd-source
curl --fail --location --output data/tofd-source/fv0.9x1.25-gtopo30-cam_fv_smooth-intermediate_ncube3000-no_anisoSGH.nc \
  https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/atm/cam/topo/fv0.9x1.25-gtopo30-cam_fv_smooth-intermediate_ncube3000-no_anisoSGH.nc
```

Run the following command **inside an sbatch script** with account bb1596,
partition gpu, one GPU, four CPUs, JAX_PLATFORMS=cpu, JAX_ENABLE_X64=1 and
`LD_LIBRARY_PATH=/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}`.
Use the installed development environment and run from the repository root:

```bash
python scripts/validate/atmosphere/tofd_offline.py --asset-only \
  --source-file data/tofd-source/fv0.9x1.25-gtopo30-cam_fv_smooth-intermediate_ncube3000-no_anisoSGH.nc \
  --asset-dir data/tofd-rebuilt
```

This reuses the public variance builder and loader, fixes fp64 subdivision 6
with 50 Lloyd iterations, checks the pinned source before building, and
requires the canonical asset hash above. A byte-different NetCDF serialization
is refused, not silently installed as the deck's asset. It emits a
`.staging.json` receipt with source/mesh/output hashes, code SHA, command and
Slurm job; existing assets are validated and reused, never rebuilt over.
The original checkpoint-consistency mode still requires `--evidence-dir` and
`--run-dir`. No checkpoints are needed for distribution. Different meshes
require the public builder and a separately recorded checksum/deck; they are
not the canonical asset selected here.
