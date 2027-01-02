# Phase-4c oracle: authoritative Mouallem/Xi-Chen duo-grid FV3 (Zenodo 8327578)

Phases 4a (c_sw) and 4b (d_sw) certified legoESM's loop-faithful reference
field-by-field against a VERBATIM Fortran extraction from
`GFDL_atmos_cubed_sphere @ 6f658bd0` — the **plain** (non-duo) FV3.  Phase 4c
re-targets the oracle to the **authoritative duo-grid FV3** the campaign
actually implements.  The shallow-water batteries of the old cube core were
deleted with that core on 2027-01-01 (git history has them).

## The oracle (Zenodo 8327578)

Mouallem 2023 (JAMES), *"Implementation of the novel Duo-Grid in GFDL's
FV3 — Code and simulations files"* (3.6 GB), fetched to
`/burg-archive/glab/users/pg2328/Code/FV3/duogrid_zenodo/` (job 9033356).
Contents:

- `atmos_cubed_sphere-symmetryclean.zip` → the **definitive duo-grid FV3
  source** (extracted to `Code/FV3/duogrid_symmetryclean/`).  This is the
  `symmetryclean` tree memory flagged as the authoritative provenance
  (Xi Chen, Princeton — the FV3 duo-grid author).
- Idealized simulation reference outputs, one dir per case, each with
  `rundir/atmos_daily.nc` (reference solution) + `input.nml` (config):
  - `C{48,96,192,384,768}.sw.case2.alpha{0,45}[.duo].hord{5,6,8,10}` —
    **Williamson-2** (solid-body rotation), duo vs non-duo, the primary
    grid-imprinting case.
  - `.sw.case{5,6,8}.*` — further shallow-water cases.
  - `.nh.case-13.*` — 3-D baroclinic wave.

## Re-pin findings (authoritative vs what phases 3-4 pinned)

Established this phase (`reconcile_production_csw.py`, sbatch on `glab`):

1. **Production grid geometry is BIT-EXACT to the certified builder.** The
   JAX `create_cubed_sphere_cdgrid(create_fv3_native_cubed_sphere(...))`
   tile-1 `area` matches `build_fv3_native_gridstruct` to 8.6e-14 (face 3 /
   rot90=1); `sin_sg`/`sina_cell` agree to 2.7e-8 (cdgrid double vs the
   certified longdouble `compute_fv3_native_angles` — sub-1e-7, not
   bit-exact; follow-up: adopt the longdouble angle build in the cdgrid).
   `cosa_cell` differs only by the rot90-induced sign flip of the signed
   non-orthogonality angle (a comparison artifact, not a grid difference).

2. **The duo-grid c_sw/d_sw DIFFER from the plain-FV3 6f658bd0 extraction.**
   The authoritative c_sw adds `flagstruct%duogrid` branches: it calls
   `divergence_corner_duo` (not `divergence_corner`), **skips**
   `fill2/fill_4corners` (the duo halos carry real cross-face data), and
   takes the `bounded_domain .or. grid_type>=3 .or. duogrid` KE/vorticity
   branch — i.e. **no `sin_sg` panel-edge special-casing**, because the
   duo-grid supplies genuine cross-face edge winds.  legoESM runs the duo branches only
   (certified stage by stage below); the phase-4a/4b reference is the plain one.

3. **The authoritative `fv_duogrid.F90` / `global_grid_gen_k2e.F90` differ
   from the luanfs mirror phase-3 pinned against** (fv_duogrid 212 lines —
   largely the mirror inlining geometry helpers the authoritative imports;
   `global_grid_gen_k2e.F90` (775 ln, Xi Chen) is a purpose-built k2e
   generator vs the mirror's monolithic `global_grid.F90` (2461 ln), same
   six-stagger structure `get_loc_{x,y}[_b,_c_x,_c_y,_d_x,_d_y]`).  Same
   author, same method — phase-3's k2e tables are expected numerically
   faithful, to be re-verified against the definitive generator.

## Duo D-grid finding (2026-07-16): not single-tile certifiable

Attempting the duo d_sw analog of the (certified) duo c_sw exposed a hard
scope boundary in the authoritative symmetryclean pipeline:

1. **Inter-panel flux averaging mid-sequence.**  The duo dyn_core averages
   the delp/temperature fluxes across panel edges BETWEEN its d_sw1 and
   d_sw2 stages (`mpp_get_boundary` + `0.5*(own+neighbor)`;
   dyn_core.F90:853-900 — "averaging ... is fundamental").  This is a
   6-face communication in the middle of the D-grid step — impossible in
   a single-tile oracle.
2. **Undefined panel-edge workspace reads.**  With the reference-run flags
   (duogrid=T, bounded_domain=F — verified from the Zenodo rundir
   `input.nml`), the `.not.bounded .or. .not.duogrid` guards are
   always-true, so d_sw1's edge blocks execute and read ut/vt panel-edge
   cells the duo interior loop never writes; dyn_core's utt/vtt are
   uninitialised stack arrays (research-grade code — there is a literal
   `!!!!! CODE CRASHES HERE !!!!!` comment at dyn_core.F90:879).  The
   Fortran values there are compiler-dependent.  Empirically, running the
   verbatim duo gates single-tile NaN'd the interior transport through
   exactly that ut(0,*)/vt(*,0) → yfx/ra_y chain.

Consequence: `d_sw(duogrid=True)` in the port RAISES (fail-loud); the
verbatim duo gates remain in the code as the base for **per-stage** duo
certification (d_sw1/d_sw3/d_sw5 driven with fully-specified inputs) and
a legoESM-side inter-panel flux-averaging analog (6-face exchange
infrastructure, like the P4b corner-B-halo precedent).  The duo c_sw cert
is unaffected (its duo branches fully define every read cell).

## Duo per-stage certification + integrated stepper (2026-07-17)

**Per-stage TRANSLATION certificates** (bit-exact uint64 vs verbatim
symmetryclean Fortran extracts on the committed C12 inputs; every
oracle input-hash + extract-SHA enforced; all codex-reviewed to SHIP):

| construct | scope | test |
|---|---|---|
| c_sw duo | full duo branch, 5 outputs | test_fv3_native_c_sw_duo |
| d_sw1 duo | transport stage, 16 tokens, defined-workspace shim | test_fv3_native_dsw1_duo |
| d_sw2 duo | delp/pt update, chained | test_fv3_native_dsw2_duo |
| d_sw3 duo | KE fluxes, WMP-delta threaded | test_fv3_native_dsw3_duo |
| d_sw4 duo | 4-corner KE fix | test_fv3_native_dsw4_duo |
| d_sw5 duo | damping/KE/vort transport, 13 tokens, single-face raw-KEE chain | test_fv3_native_dsw5_duo |
| d_sw6 duo | final circulation winds | test_fv3_native_dsw6_duo |

**Integrated six-face duo stepper** (`fv3_native_duo_stepper.py`,
codex SHIP): certified stages + both inter-panel averaging analogs
(dyn_core 853-900 C-ring, 968-1020 BGRID — truth-tiered vs a
geometry-derived 24-edge contact table) + geopk(SW)/p_grad_c/
one_grad_p ports.  Balanced W2 at C12: mass exact, interior departure
0.6 m/s @2 h, edge saturating ~14 m/s (interim index-copy exchanges).

**Duo-target quantification** (job 9075107): C24 5-day W2 stable,
v_ll ~17 m/s steady; gate score 179x/101x the C24-scaled duo envelope
(0.1416/0.0579).  The duo edge-cleanliness target requires the full
extended-halo consistency bundle.

**Ext-bundle measurements** (all flag-gated OFF): extended-lattice
gridstruct (interior bitwise, halos real) + per-stagger k2e remaps
(halo accuracy 0.42 -> 0.0025 on analytic fields) SHIPPED; but every
lightweight in-stepper swap measured WORSE than the coherent interim
(position-only 22/21.6; basis-corrected D 17.4/27.9 vs interim
8.3/14.0) — piecewise approximation of the duo ext machinery injects
errors comparable to those it fixes.  Evidence-driven roadmap: adapt
the stepper (reference numbering) to the certified production
ext machinery (create layout: ext_vector_dgrid basis='covariant',
pad_halo(duogrid)) via the _GNOMONIC_ED_FACE_PERM/_ROT adapter, all
fields + metrics switching together.

**FAITHFUL EXT PORT (4e3fe4a7e + 3474ecf24)**: `fv3_native_ext_vector`
ports the authoritative machinery outright in the stepper's reference
numbering (no create-layout adapter): ext_scalar A/B (own-stagger k2e
rings + 9-slot corner Lagrange) and ext_vector D/C via the upstream
lat-lon intermediary — c2l_ord2(_cgrid) with exact a11..a22 on kinked
mpp-state metrics, geographic exchange on the ng=4 lattice
(set_bd_ext_duo), A-table cube_rmp rings 1..4, corner Lagrange, then
cubed_a2d/a2c projection onto the a2stag ext bases and the S/N-then-W/E
strip writes (fv_duogrid.F90:626-975).  Upstream itself rejects
per-stagger vector remapping as noisier (:678-681) — consistent with
the earlier lightweight-swap measurements.  Halo strips vs
analytic-through-identical-projection truth: 0.152 m/s at C12.
**C12 ablation (SB5a protocol, one FLAG — bundle-level attribution
only: the flag switches halo metrics, A/B scalar exchanges, D/C vector
exchanges, bases and corner handling TOGETHER; it does not isolate the
vector port)**: edge du48 13.99 → 8.25 (−41%), du12 8.28 → 5.01,
interior du12 0.54 → 0.35, ddelp12 1.42% → 0.97%, mass exact; interior
du48 1.33 → 1.86 (small degradation, C24 arbitration pending).  Bugs the analytic gate caught:
create-vs-reference face layout in the ext bases (ext_parity_lonlat_ref
fixes), staggered corner abscissae needing the ng=4 A lattice, and the
c_sw sin_sg(5) tiny-floor patch poisoning the a-matrix (recomputed from
inner(ec1,ec2)).

**EXT-BUNDLE CERTIFIED (codex r4 SHIP, 667ad2b0d)**: independent
Fortran projection oracle (fv3_extproj_*: verbatim a2stag_metrics +
cubed_a2d/a2c; bases 1e-13, projections 1e-12, mutation-discriminated,
sha-enforced fixture) + guards/provenance closures.  Corner-fill wedge
accuracy (codex probe, C12): lagrange default 0.084 m/s; the a2d
variant carries ~3.9 (ring-4 index-copy contamination) and is labeled
a NONFAITHFUL measurement variant.  ~~C24 W2 gate: ext bundle
23.70/4.08 = 251x/106x of the duo envelope vs interim 179x/101x — the
max sits at CUBE VERTICES (interim: edge-midlat), so the ext swap
cleans edges but excites vertices; wedge VALUES exonerated (0.084),
open suspects: divgd B-corner feed into the nord damping, C-vector
wedges, ext halo metrics under d_sw5's full-domain vorticity prep.~~
**[VOID — these gate scores and the "vertex physics" reading were
old-diagnostic-lens artifact; see RE-BASELINE below.  The translation
certificates and wedge-value probe in this paragraph remain valid.]**

## RE-BASELINE (2026-07-18): the duo-stepper W2 gate numbers above are VOID — diagnostic artifact

Every `run_duo_stepper_w2` gate score quoted above (interim 16.93/3.91,
ext bundle 23.70/4.08 "251x/106x of the duo envelope", the −metrics
19.64/3.71 attribution arm, and the day-5 vertex-butterfly maps) was
dominated by the runner's own covariant→geographic diagnostic: the
central-difference tangent-basis inversion breaks at vertex-adjacent
cells (bases straddle the corner kink) and paints a ±15 m/s butterfly
onto the DAY-0 analytically balanced state.  The decisive test — score
the initial condition through the same lens — was never run until now.
The attribution table's *rankings* may retain directional meaning; its
absolute values and the "vertex physics" interpretation do not.

Honest lens = the certified upstream `c2l_ord2` a-matrix operator
(the Zenodo runs' own ua/va output used the ord4 sibling; ord2
residual is O(dx²): day-0 floor 0.0705 at C12, 0.0181 at C24 —
clean second-order quartering).

**Honest-lens results (bounded-conventions lane, ext bundle):**

| run | day-0 | day-5 (or day-1) | note |
|---|---|---|---|
| C12 plain conventions | 0.0705 | **13.48** (d1) | the REAL vertex error: the plain lane |
| C12 bounded | 0.0705 | 0.1881 (d1) | 72×/29× (max/rms) better than plain |
| C24 bounded | 0.0181 | **0.0473 / rms 0.0176** (d5) | saturated by day 3, no growth |
| Zenodo duo C48 target | — | 0.0236 / 0.0096 (d5) | C24 sits ON the 2nd-order curve toward it (2.0×/1.8× at 2× coarser); C48 run in flight |

The C24 day-5 map has NO vertex-concentrated signal (thin ~0.02-0.03
face-edge bands + smooth c2l-floor pattern remain; discriminating
model-residual vs ord2-lens-floor: compare against a c2l_ord4 lens —
follow-up).

**The bounded-conventions discovery** (see `gen_boundedgs_oracle.py`
lineage + `tests/grids/test_fv3_native_boundedgs.py`): duo runs take
the `bounded_domain=T` grid-init arms on the extended own-face gen_k2e
lattice (proven from the Zenodo C48 fms.out: duo da_min_c differs from
the plain run's; our bounded gridstruct reproduces the log to print
precision), with FMS radius 6371200 m and omega 7.2921e-5.  The vertex
B-node geometry under bounded is the exact regular 120° kink
(cosa=-1/2, sina=√3/2, rsina=4/3) — no poison, no special case.  Model
consequences certified per-guard: d_sw1's sin_sg edge ut/vt
replacement and d_sw4's corner-KE fix are SKIPPED on the bounded lane
(they fire only under plain conventions), and every stage gsf threads
`bounded_domain` from the gridstruct.

Caveat: the SW-matrix ladder numbers in this doc (A=0.54 … E=NaN) come
from the `run_atmosphere_test_matrix` pipeline — a DIFFERENT remap
diagnostic whose day-0 residual has not yet been audited; verify
before trusting those absolutes either.
