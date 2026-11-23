# CAM6 Beljaars TOFD configuration and data

Production remains off: `ExperimentConfig.tofd_beljaars=False` and
`PhysicsConfig.tofd_beljaars=False`. An opt-in deck is
`config/amip/amip_tofd_beljaars.yaml`; no production deck was modified and no
prognostic variable/carry was added. CLI: `--tofd-beljaars` /
`--no-tofd-beljaars`, `--tofd-sgh30-file`, `--tofd-sgh30-sha256`,
`--tofd-wind-width-ms`. Runtime/resolved JSON keeps a typed `tofd` dictionary
(`TOFDParameters`, including `wind_width_ms`), plus path, SHA and enable fields.
The asset carries the remap method, pinned CAM/source hash and mesh fingerprint.
`__param_spec__` marks the fit coefficients as pinned empirical constants and
the wind width as voted numerics, rather than inventing calibration bounds.

SGH30 asset (metres, all MPAS cells, no coastal renormalization):
`/work/bb1596/b309178/diffESM/legoesm_ap/data/orography/cam6/sgh30_cam_a03b84b7c4_3cb2681492683e4aa31019a95b04240b52d1c65b111c0fdb94edf0202c3a15f1_bilinear_variance.nc`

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

**AGU-tree placement (KNOWN DIFFERENCE, branch agu2026/snow-tv-tofd).** This
older campaign tree lacks main's sequential post-macmic pipeline (radiation and
GWD after macmic); its "once" modules (radiation, GWD, surface bulk) still run in
parallel on the start-of-step state and their tendencies are summed with the
macmic result. TOFD is therefore applied as ONE sequential update at the END of
the physics step: the state is advanced by the summed tendency of every other
module of that step (dt = physics interval, CAM physics_update), TOFD's kernel,
halo refresh and diagnostics run unchanged on that state, and its tendency is
added to the total (ledger row other_physics). It thus sees post-radiation and
post-GWD winds/temperatures, whereas Gentine's main port runs it after macmic
but BEFORE radiation/GWD (which then see the post-TOFD state), and CAM6 runs it
inside the vertical-diffusion solve in tphysac (after macmic and radiation,
before GWD), so here GWD's tendency is from the pre-TOFD start-of-step state. The held-radiation and cadence-cache
variants include the TOFD update in the same way. TOFD off builds nothing and
is bit-for-bit the baseline tree. The pinned asset above is for the
subdivision-6 mesh; subdivision-5 (RES=5) runs need their own asset (see
VALIDATION.md).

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

Known differences: differentiable wind width 0.1 m/s (zero recovers CAM);
isolated backward Euler without the rest of CAM's residual diffusion/ksrfmin;
MPAS projection and energy-adjoint spatial allocation; FV variance remapped
rather than native sub-3km MPAS terrain. Per-column maximum default rate gaps
for the three CAM oracle columns are 1.9005612801565675e-8,
5.251469587525394e-8, 8.856313448465762e-8 s^-1 (Slurm 29171614).
Offline comparison uses instantaneous day30/day210 checkpoints, not monthly
means or an equilibrated response. Detailed receipts live in the requested
`tuning_strategy/virtual_T/tofd/impl/` directory.
