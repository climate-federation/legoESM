# ICON 3-D LES turbulence with terrain metric terms (Smagorinsky and Deardorff TKE) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `les_sgs_3d_metric`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/atm_phy_les/mo_sgs_turbmetric.f90` (3523 lines, 7 routines) with its code include `smagorinsky_strain_rate.inc`. What it does:
from edge wind, vertical wind, temperature and moisture it computes the strain rate, an eddy viscosity (Smagorinsky with Lilly's
stability correction, or Deardorff's prognostic subgrid TKE) and the diffusion of edge wind, w, theta, qv and qc in all three
directions, with the slopes of terrain-following layers in every gradient and flux divergence. ICON uses it only with inwp_turb 5
or 4 and les_metric = .TRUE.; neither is a default.

Status: stage A done (compiled oracle, fixtures, controls, coverage). Stage B (JAX port) has not started. Nothing in the model changed.

## Scope: the routine table

`docs/icon_port/schemes/les_sgs_3d_metric.json`, one row per routine; all flags are false until the port exists.

| routine | decision |
|---|---|
| `drive_subgrid_diffusion_m` (:80) | port as one step; not its allocation, index ranges, halo exchange, nor `surface_conditions` (surface fluxes are plain inputs) |
| `smagorinsky_model` (:269) with the include | port |
| `prognostic_tke` (:733) with the include | port |
| `diffuse_hori_velocity` (:1159) | port, explicit and implicit, with the momentum flux profiles |
| `diffuse_vert_velocity` (:1968) | port, explicit and implicit |
| `diffuse_scalar` (:2459) | port for theta, qv, qc, explicit and implicit, with the flux profiles |
| `diffuse_tke` (:3189) | port, explicit and implicit |

Used by these routines and already in the repository (leads for stage B; RULE 4: reuse, do not port again):

| ICON | repository |
|---|---|
| `cells2edges_scalar`, `cells2verts_scalar`, `rbf_vec_interpol_vertex/_edge/_cell` | `core/operators_icon.py`: `cell_to_edge`, `cell_to_vertex`, `rbf_vertex`, `tangential_wind`, `rbf_cell` |
| `vert_intp_full2half_cell_3d`, `brunt_vaisala_freq` | `turbulence/icon_tmx.py`: `full_to_half`, `brunt_vaisala` |
| `SQRT(MAX(0, mech/2 - N2/Pr))`, `MAX(km_min, .)` | `icon_tmx.py`: `stability_term_classic`, `eddy_viscosity_floor` |
| `tdma_solver_vec` | `timestepping/tridiagonal.py: thomas_solve(operation_order="icon_tdma")` |
| `tdma_solver` (TKE only) | NOT the same arithmetic: it divides by the pivot instead of multiplying by its reciprocal (T5) |
| wind at the four vertices of an edge, stress at the edge | `icon_tmx_horizontal.py`: `_at_vertices` (private), `normal_component_at_edge` |
| slopes `ddxn_z_full`, `ddxt_z_full` | `dynamics/gcm/icon_nh_metrics.py`; the slopes at cells and vertices do not exist in the repository: plain inputs here |

Search done: `grep -rlniE "deardorff|smagorinsky|tke_sgs|sgs_tke"` and `grep -rnE "ddxn_z|ddxt_z"` over `packages`. There is no other triangular-grid
LES closure with metric terms and no Deardorff closure on that grid (`_future/tke_sgs_plane.py` is a plane-grid TKE scheme).

## The oracle

Files here: `stubs.f90`, `stubs_intp.f90` (framework: storage and loop bounds, no arithmetic; started from `../aes_tmx/stubs.f90`), `extract.py`
(sha256 check of five ICON files and the verbatim pieces), `oracle_wrapper.f90` (BIND(C) entries, no arithmetic), `fixtures.py` (seeded inputs),
`run_oracle.py` (run, compare, probe, coverage, budget). Job file: `scripts/cluster/icon_physics/build_run_les_sgs_oracle.sbatch`.

- ICON's scheme file, `mo_nh_vert_interp_les`, `mo_icon_interpolation_scalar`, `mo_intp_rbf`, `mo_les_config`, the constants and libiconmath
  (a66ba16b) are compiled unmodified with gfortran 10.2.0, `-O0 -ffp-contract=off -finit-real=zero`, glibc 2.28. The scheme file gets
  `-DPRIVATE=PUBLIC`, so its routines can be called one by one (vote Q1); OpenMP and OpenACC are off.
- `levels_horizontal_mean` comes from two verbatim spans of `mo_statistics.f90` (:749-872, :995-1018); the MPI sum is a no-op, which is
  what ICON's own `gather_sums_1D` does on one process.
- A step-by-step run calls the routines in the driver's order (lines 113-193 of the driver are included byte for byte) and banks the arrays after each.
  ICON's own driver, called once from the same inputs, must give the same bytes: it does in all 11 cases.
- The stub of `sync_patch_array` stores a copy of what ICON hands to the halo exchange. That shows three arrays that are local to ICON:
  the new edge wind (`vn_new`), the edge tendency of w (`hor_tend_w`) and theta on half levels (`theta_ic`).
- One block, `nproma` = 120 (the largest of the three entity counts), every index range = the whole closed sphere.

## Fixtures

`banked/fixtures/`: `grid.npz`, `metrics_terrain.npz`, `metrics_flat.npz` and one file per case (`in_*` inputs, `set_*` settings, `out_*` ICON's arrays).
Arrays are [cell|edge|vertex, level], level 0 = model top. A rerun reads the banked inputs, so it does not depend on numpy's maths functions.

Grid: the repository's 80-cell icosahedral grid shrunk from Earth size to a radius of 800 m (triangle edges about 450 m), so that slopes and horizontal
gradients are as large as the vertical ones, as in LES (vote Q6). Building the grid at 800 m directly does not work: ICON's default width of
the RBF kernel depends on the resolution in km and gave reconstruction coefficients up to 1785 (0.68 on the Earth-size grid); the first
bank, whose winds were wrong by orders of magnitude for that reason, was thrown away. Eight levels below 2.4 km.
`metrics_terrain`: hills with slopes up to 0.45, stretched layers. `metrics_flat`: uniform 300 m layers, all slopes 0. The edge slopes and layer
metrics follow the definitions of `mo_vertical_grid.f90`; the slopes at cells and vertices are made by ICON's `init_vertical_grid_for_les`.
The cell winds u, v are the RBF reconstruction of vn, as in ICON. Surface fluxes of heat and moisture are positive upward: ICON adds them to the lowest level (:3092), and the flat water budget closes with that sign.

| case | metric | what it adds |
|---|---|---|
| `smag_implicit` | terrain | ICON's namelist defaults (Prandtl 0.33333333333, km_min 0.001, implicit); flux profiles on |
| `smag_explicit` | terrain | explicit vertical scheme |
| `smag_flat` | flat | no slopes: the overlap with the ported flat TMX kernels |
| `smag_dry_floor` | terrain | dry branch, Prandtl 0.7, km_min 20 (the floor then also binds where the viscosity is not zero), explicit |
| `smag_rest` | terrain | no wind: zero shear, signed zeros |
| `smag_band` | terrain | 40 columns with N2/Pr within 3 % of half the shear term, 40 with Km within 3 % of km_min (inputs found with the oracle itself) |
| `tke_implicit` | terrain | Deardorff, implicit |
| `tke_explicit` | terrain | Deardorff, explicit, flux profiles on |
| `tke_explicit_below` | terrain | the same with other values in the level below the TKE array: isolates the out-of-bounds read |
| `tke_edges` | flat | cells with TKE exactly 0, exactly neutral columns, km_min 0.5, a 60 s step (negative TKE is reset) |
| `tke_band` | terrain | stability length within 3 % of the grid length, km_min 52.5 |

Arms reached (counts over 80 columns x 7 interior half levels, 640 cells, 1080 edge or 378 vertex points; MIN and MAX have no branch at `-O0`, so gcov cannot
see them and `run_oracle.py` counts them on the banked arrays; job 11942260). `run_oracle.py fixtures` fails if one of the 42 sides is never reached over the cases together:

| switch | taken / not taken, points within 1 % |
|---|---|
| MAX(0, mech/2 - N2/Pr) | zero 174 to 346, positive 214 to 386 per case; `smag_band` 92 points within 1 % of the shear term |
| km_min floors, Smagorinsky | both sides at cells, vertices, edges and half-level cells in every case; `smag_band` 35 / 6 / 75 / 39 points up to 1 % above |
| km_min floors, Deardorff | both sides at vertices and edges (km and kh) in every case, at cells in `tke_edges` and `tke_band`. Thin just above the floor: `tke_band` has 2 / 1 / 5 / 4 / 3 points up to 1 % above it for km at cells, vertices, edges, half-level cells and kh at edges |
| dthvdz > 0 | 308 to 348 stable, 112 to 235 unstable, 140 exactly neutral in `tke_edges` |
| MIN(l_grid, l_stable) | stability length smaller 170 to 341; grid length smaller in stable air 5 to 155; 105 stable points within 1 % in `tke_band` |
| lowest level, 1.8 dz | below both lengths 14 to 18, below the grid length only 1 to 5, above the grid length 61 (terrain) or 80 (flat) |
| negative TKE reset | 30 points in `tke_edges` (11 from a positive TKE, 19 from TKE exactly 0, which is reset to 0; the count is read off the result, and gcov confirms it: line :1093 ran 60 times in the two runs of the case), none elsewhere; 48 points there start with TKE exactly 0 |

## Controls

Banking job 11942260 (commit 1e02c17249) made the bank; enforcing job 11942301 (commit f252f604a2) ran the committed files against it and ended with `ORACLE_JOB_DONE`. Logs:
`/burg-archive/glab/users/pg2328/_icon2_build/les_sgs_3d_metric/logs/oracle-<job>.out`.

- `r8` (`-fdefault-real-8`): `379/379 output arrays bitwise equal -> BITWISE`. Stronger: ICON's object file has the same sha256 with and without the
  flag, so the file holds no default-real literal or variable.
- `cov` (`--coverage`) and `bounds` (`-fcheck=bounds`): `379/379 ... -> BITWISE`. The second one also shows that nothing reads or writes out of bounds
  apart from P3 below, whose array the fixtures extend.
- `undef`: signalling NaN in every local, `p_test_run = .FALSE.`, NaN in the work arrays that the driver allocates without setting them:
  `45 arrays of the Deardorff cases depend on unset memory, none of the Smagorinsky cases -> AS DECLARED`. The list with levels is `banked/undefined.txt`.
  A constant fill of the heap (`MALLOC_PERTURB_`) was tried first and missed the dependence of w, because it cancels in differences.
- `tke_explicit` and `tke_explicit_below` must differ in exactly `diff_tke`, `tke_new` and the levels 1..nlev of `tke_tracer_new`: `RESULT level below the TKE array: changes [...]`.
- planted failure: one output changed in its last bit is rejected (`RESULT control: one changed last bit is rejected`).
- ICON's driver against the step-by-step run: `BITWISE` in all 11 cases (12 arrays each; the arrays banked under `km_ic` and `kh_ic` are ICON's `tkvm` and `tkvh`).
- a normal run reads the banked inputs and must reproduce the bank, its manifest (fixtures, harness files, ICON's object file) and the five listings.

## Defects of ICON's Deardorff path at this commit, and how the oracle pins them

These concern `inwp_turb = 4` only; the Smagorinsky path reads no unset memory (control `undef`).

| id | defect | evidence | pin |
|---|---|---|---|
| P1 | `kh_ie` (:63) is never allocated in this module (the flat module allocates its own), but `prognostic_tke` writes it (:1134, :1142) and `diffuse_scalar` reads it (:2855). ICON's driver crashes | probe `kh_ie`: exit 139 (segmentation fault) | the wrapper allocates it before the call (vote Q2) |
| P2 | `prognostic_tke` declares local `vn_ie`, `vt_ie` (:766-767) that hide the module arrays. `diffuse_hori_velocity` and `diffuse_vert_velocity` then use the module arrays, which nobody has set | control `undef`: ddt_u, ddt_v, ddt_w, w change at every level they are set | 0, which is what ICON itself sets when `p_test_run` is on (:149-157). With zeros the parts of the metric terms that use the edge winds at half levels vanish on this path; the parts that use the vertex winds (`u_iv`, `v_iv`) and w stay |
| P3 | `diffuse_tke` reads the full-level TKE at level nlev+1 (:3305-3306 and :3416), outside the array. In ICON that is level 1 of the next block, or of the next tracer | probe `tke_bounds`: "Index '9' of dimension 2 of array 'var' above upper bound of 8" | the fixtures give the array a level nlev+1 with random banked values (`in_tke_tracer[:, 8]`, vote Q4) |
| P4 | `diffuse_tke` reads two unset local values at the lowest half level: `nabla2_ie` at nlev (set for 2..nlev-1, read to nlev) and `km_e` at nlev+1 (then floored by km_min) | control `undef`: TKE at levels nlev and nlev+1 | 0 through `-finit-real=zero` (vote Q3), so `km_e(nlev+1) = km_min` |
| P5 | `diffuse_tke` multiplies the horizontal TKE gradient by the module `km_ie` (:3346), which the driver has just set to 0 (:147): the horizontal TKE flux is 0 at the half levels ICON computes (2..nlev-1; nlev is P4) | read off the code | none needed: defined behaviour, ported as it is |

Vote Q5 (GLM and codex against Claude): the port's Deardorff step takes the level below the TKE array as a REQUIRED argument; it does not hide a choice.

## Places that look wrong or unfinished in the source, to be ported as they are

Read off the code, not tested against a reference. They go into the port's KNOWN LIMITS.

- `smagorinsky_strain_rate.inc:81, 93, 102`: ICON's own notes "todo: vertical metric term multiplicator is missing" (D_13, D_23, D_33).
- The same file: the slope term of D_12 is subtracted, that of D_22 (:90-91) and D_23 (:98-100) along the same direction is added.
- `diffuse_hori_velocity`: the "divergence" of the slope term is D_11 + D_12 + D_13 (:1460), not D_11 + D_22 + D_33. Explicit scheme: the lower
  flux uses `inv_ddqz_z_half_e` at jk, not jk+1 (:1531); at the top and lowest level the vertical momentum flux is counted twice (:1572-1595,
  :1607-1653), at the lowest level with `km_ie` of level 1 (:1635) and with a slope factor that multiplies only one of two w values (:1613-1615).
- `diffuse_vert_velocity`: the outward normal flux divides by the full distance between cells (:2103), the inward one by half the vertex
  distance (:2121); the tangential flux to vertex 2 takes `inv_ddqz_z_half_v` at jk-1 (:2167), that to vertex 1 at jk (:2186).
  ICON marks :2165 and :2184 with "check orig. code"; both divide by `edge_vert_length`.
- `diffuse_vert_velocity`, implicit: the matrix has (slopes + 2) (:2328-2336) where the explicit form has 2 (1 + slopes) (:2291-2301).
- `diffuse_scalar`: one of the slope terms, `metric_tend_e`, is set to 0 at the lowest level (:2822), while the slope part of the horizontal gradient stays (:2855-2862); the explicit scheme leaves out the tangential slope at the top and lowest level.
- `diffuse_tke`: the implicit matrix has the factor 2 (slopes + 2), twice that of the explicit form on flat layers; its row 2 subtracts c(jc,1),
  which is 0, instead of c(jc,2) (:3481); the explicit form divides by the full-level thickness (:3420).
- `prognostic_tke`: the viscosities of the new step are made from the old TKE (:1096), and the shear production uses the old viscosity.

## Water budget (coordinator's question about mass)

The horizontal flux divergence of `diffuse_scalar` has no layer thickness, as in ICON's TMX. `run_oracle.py budget` measures the change of
sum(area rho dz q) by ICON's own tendencies minus the surface source:

| case | metric | qv: residual / sum of absolute changes | qv, kg/m2/day | qc: residual / sum of absolute changes |
|---|---|---|---|---|
| `smag_implicit` | terrain | +2.4e-3 | +1.1 | -2.9e-4 |
| `smag_explicit` | terrain | +3.5e-3 | +2.0 | -1.6e-4 |
| `tke_implicit` | terrain | +2.7e-3 | +0.41 | -1.3e-4 |
| `tke_explicit` | terrain | +2.9e-3 | +0.38 | -4.1e-4 |
| `smag_flat` | flat | -1.5e-14 | -7e-12 | -8.5e-16 |
| `tke_edges` | flat | +2.0e-15 | +2e-13 | +3.0e-17 |

(Synthetic fields with strong small-scale gradients over slopes up to 0.45; the size in a real run is not known. The residual contains the horizontal
and the vertical part: with slopes, the implicit matrix rows are not symmetric in the thickness weighting either.)

So the same kind of loss as in TMX does occur on terrain. Not decided here: see OPEN FOR COORDINATOR.

## Translation rules found so far (for stage B)

From the oracle object (`banked/minmax_sites.txt`, `banked/libm_calls.txt`) and gfortran's expression trees (`<build out>/tree/`).
The rules T1-T18 of `../aes_tmx/RULES.md` apply to the shared kernels.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `x**2` (include :107-108) | six sites; integer exponent | `x*x`; there is no libm call in the strain rate |
| T2 | `(ddqz_z_half*area)**0.333333_wp` (:1064) | the only `pow` of the file; real(8) exponent with six digits | glibc `pow` hook; not `cbrt`, not 1/3. Depends on the grid only |
| T3 | `MAX(0, x)` under the root (:620) | 1 site | `maxsd`: `(x > 0) ? x : 0`, so -0.0 gives +0.0; `fmax_gf10(x, 0)` |
| T4 | `MAX(km_min, y)`, `MIN(l_grid, l_stable[, 1.8 dz])` | 13 sites. Element-wise forms (:666, 685, 706, 721, 1118, 3260): `(km_min > y) ? km_min : y`; array forms (:1139-1142, 3277): `(y > km_min) ? y : km_min`; MIN left to right | the orders differ only for NaN and signed zero, which no fixture produces |
| T5 | `tdma_solver` (iconmath, :3507) | TKE only, b diagonally dominant | `m = b - c'a`, `c' = c/m`, `d' = (d - d'a)/m`; a third operation order next to `icon_tdma` |
| T6 | sums and products as written | everywhere | left to right; note the factor order of every flux, for example `- 2/3 * (...) * inv_dz * slope` |
| T7 | loop index after the loop (:1642-1652, `jk` = nlev) | explicit scheme, lowest level | level nlev |
| T8 | strain at half levels accumulated in three loops (:430-520) | nlev >= 6 (below that the top and bottom loops overlap and count levels twice) | half level k = `wgtfac_e(k)*D(k-1)` first (the level above), then `+ (1-wgtfac_e(k))*D(k)`. These weights are the other way round than in `vn_ie` and in the repository's `full_to_half`, which cannot be used here; the top and lowest half level start from 0 and add three terms in loop order |
| T9 | levels ICON does not set | `mech_prod`, `bruvais` at the first and last half level (the fixtures start them at -999, banked as `in_mech_prod` and `in_bruvais`, so the output shows -999 there); `ddt_w` at the first and last half level, except that `p_test_run` clears the whole array (:2025-2028); `diff_tke` there | keep the previous value; `diff_tke` and `hor_tend_w` are banked only at the levels ICON sets |
| T10 | pentagon vertices | ICON repeats a valid index with coefficient 0 | the repository pads with -1 and masks; `run_oracle.py: _index` substitutes the last valid index |
| T11 | flux profiles are added to what is already there: theta, qv, qc at all half levels (:3151-3168); u and v at half levels 2..nlev+1 only, half level 1 is set to 0 (:1936-1947) | `sampling` on; off leaves them untouched | the fixtures start the profiles at random non-zero values (`in_profiles`) and bank them in both states |

Switches on traced state (RULE 5, stage C): MAX(0, .) under the root; the floors km_min at six places (Smagorinsky: cell, vertex, edge, half-level
cell; Deardorff: also kh at edges and twice inside `diffuse_tke`); stable or not (dthvdz > 0); MIN of grid and stability length and of 1.8 dz; the reset
of negative TKE. Not traced: closure, vertical scheme, dry, sampling, scalar kind.

## UNCOVERED

- Lateral boundary rows, nests, more than one block, halo exchange, MPI sums, mixed precision, OpenACC, OpenMP and the `__LOOP_EXCHANGE` loop order.
- `msg_level` printing (one line per routine except `prognostic_tke`, never executed) and the unknown-scheme fall-through of the two SELECT CASE blocks
  (ICON does nothing for a `vert_scheme_type` other than 1 or 2).
- `p_test_run = .FALSE.` runs only in the control `undef`, not in the coverage build.
- NaN inputs. ICON defines no behaviour for them.
- gcov lists the allocation lines :121-135 and :243 as never executed (these are the error branches of ALLOCATE and DEALLOCATE) and untaken branches on
  subroutine headers and on tracer_qc (never reached with another value). Full list: `banked/coverage.txt`.

## Votes

Question texts in short; the answers of 2026-12-24 (Claude / GLM / codex).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | reach private routines: `-DPRIVATE=PUBLIC` on the unmodified file (A) or a generated copy (B) | A | A | A | A |
| Q2 | `kh_ie`: allocate it in the wrapper and show the crash (A) or call the path untestable (B) | A | A | A | A |
| Q3 | unset memory: pin to 0, list the affected outputs with a NaN build (A) or leave NaN (B) | A | A | A | A |
| Q4 | level below the TKE array: random banked input (A) or a copy of the last level (B) | A | A | A | A |
| Q5 | the port's full Deardorff step: copy the last level (A), zero (B), required argument (C) | A | C | C | C |
| Q6 | sphere of 800 m (A) or Earth (B) | A | A | A | A |
| Q7 | 8 levels (A) or 20 (B) | A | A | A | A |
| Q8 | case list as proposed (A) or changed (B) | A | B: add sampling to a Deardorff case | B: add a pair that differs only below the TKE array | B, both added |
| Q9 | flux profiles in scope, statistics routines from verbatim spans (A) or left out (B) | A | A | A | A |
| Q10 | show local arrays through the halo-exchange stub (A) or outputs only (B) | A | A | A | A |
| Q11 | step-by-step run that must equal ICON's driver (A) or driver only (B) | A | A | A | A |
| Q12 | closed sphere only, the rest UNCOVERED (A) or a boundary case (B) | A | A | A | A |
| Q13 | the 800 m sphere is the Earth-size grid shrunk (A), because the grid built at 800 m gets RBF coefficients up to 1785 | A | A | A | A |
| Q14 | cell winds are the RBF reconstruction of vn (A) or independent fields (B) | A | A | A | A |
| Q15 | inputs next to the switches: `smag_band` and an added case `tke_band`, within 3 % (A) or other (B) | A | A | A | A |
| Q16 | time step 3 s; km_min 20 in `smag_dry_floor`, 40 in `tke_band`, 0.5 and 60 s in `tke_edges` (A) or other (B) | A | A | A | A; 40 was replaced later, see Q20 |
| Q17 | `diff_tke`, `hor_tend_w` banked only at the levels ICON sets (A) or everywhere with the pinned zeros (B) | A | A | A | A |
| Q18 | unset-memory control writes NaN into the work arrays (A) or other (B) | A | A | A | A |
| Q19 | the manifest pins the hash of ICON's object file (A) or other (B) | A | A | A | A |

Q13 to Q19 were built first and voted afterwards, in the harness review.
| Q20 | km_min of `tke_band` 52.5 instead of 40 (A) or other (B) | A | A | A | A |
| Q21 | the gate asks for at least 1 point per switch side over all cases (A) or more (B) | A | A | A | A |
| Q22 | flux profiles start at random non-zero values, banked with sampling on and off (A) or other (B) | A | A | A | A |
| Q23 | `mech_prod`, `bruvais` start at -999, the moisture tendencies at 1 (A) or other (B) | A | A | A | A |
| Q24 | the synthetic fields as in `fixtures.py`: seeds 1 to 10 with separate streams, 40 m hill amplitude, layer stretching, wind, theta, moisture, surface flux and TKE amplitudes (A) or other (B) | A | A | A | A |
| Q25 | five builds, none optimised (A) or other (B) | A | A | A | A |

Q20: 40 had failed the new gate. 52.5 was then picked by scanning floors from 40 to 80 in steps of 0.5 over the banked arrays; only 52.5, 53 and 57 give all five
Deardorff floors at least one point within 1 % above. So the choice was made after seeing the counts, and the margin is thin (one point for km at vertices).

## Review of the harness

Round 1 on commit 15e5b95e13 (bank of job 11942107, enforcing job 11942114): codex FIX, GLM FIX.

| from | finding | outcome |
|---|---|---|
| codex | the dry case checked that ICON clears the moisture tendencies but did not bank them | fixed: ICON's two lines run verbatim as step 10 from tendencies of 1, and the result is banked |
| codex | the count of negative-TKE resets (11) left out resets from TKE exactly 0 | fixed: 30, of which 19 from 0 |
| codex | rule T8 had the two interpolation weights the wrong way round | fixed after reading :448-457 and :476-484 |
| codex | flux profiles started from 0 and were banked only when sampling, so overwriting instead of adding would pass | fixed: random non-zero start, banked in every case |
| codex | a port that clears the levels ICON leaves alone would pass | fixed for `mech_prod`, `bruvais`: they start at -999 |
| codex | the bounds probe accepted any Fortran runtime error | fixed: the exact message is required |
| codex | P2, P5 and the note on :2822 claimed too much | fixed |
| GLM | nothing required the pair that isolates P3 to differ | fixed: gate on exactly three arrays |
| GLM | counts of the switch sides were printed, not required | fixed: gate on 42 sides. It failed at first: `tke_band` had no km at vertices or half-level cells within 1 % above the floor of 40 (job 11942211), hence Q20 |
| GLM | the sign of the surface fluxes was only asserted | holds: :3092 adds the flux to the lowest level, and the flat water budget closes to 1.5e-14 with it |
| GLM | `tkvm`, `tkvh` and, for TKE, `mech_prod`, `bruvais` are not banked | does not hold: they are banked as `km_ic`, `kh_ic`, and `prognostic_tke` does not use the other two |
| GLM | no run is compared with the bank | does not hold: GLM saw only a shortened job file; job 11942114 printed `RESULT compare fix_oracle vs fixtures: 369/369 output arrays bitwise equal` |

Round 2 on commit 22916bb42b (bank of job 11942218, enforcing job 11942223: `379/379 output arrays bitwise equal`): GLM SHIP, codex FIX.

| from | finding | outcome |
|---|---|---|
| codex | T11 said that u and v profiles accumulate at every level; ICON sets half level 1 to 0 | fixed after reading :1936-1947 |
| codex | the gate on the P3 pair compared the input column nlev+1 of the TKE tracer too, which always differs | fixed: only the levels ICON writes; they do differ |
| codex | a deleted counter would shrink the gate silently | fixed: exactly 42 sides are required |
| codex, GLM | a TKE of 0 that stays 0 is counted as a reset | cannot be told apart in the result; gcov settles it: line :1093 ran 60 times in the two runs of `tke_edges`, that is 30 resets, as counted |
| GLM | the starting values -999 and 1 were set by the script but not banked as inputs | fixed: `in_mech_prod`, `in_bruvais`, `in_ddt_qv`, `in_ddt_qc` |
| GLM | no enforcing run against the new bank shown | job 11942223 (it ran while GLM was reading) |

Round 3 on commit f252f604a2 (bank of job 11942260, enforcing job 11942301), on these fixes only: codex SHIP, GLM SHIP. The 713 arrays of the bank
of round 2 are byte for byte unchanged in the final one; only the four new input arrays were added. GLM's one remaining point, that no enforcing run was shown for
the new bank, is answered by job 11942301: `379/379 output arrays bitwise equal -> BITWISE`, manifest agrees, `0 of 5 banked listings differ`.

UNASKED decisions: none known. Q13 to Q25 were built first and voted afterwards; all three votes agreed with what was built.

## OPEN FOR COORDINATOR

1. Water on terrain: ICON's horizontal scalar diffusion does not conserve qv and qc over slopes (1e-3 of the gross change here; round-off on flat layers). Should the
   port conserve by default with a setting for exact ICON, as decided for TMX? The TMX exemption covers TMX only.
2. The Deardorff path cannot run in ICON at this commit (P1) and reads unset memory once `kh_ie` is allocated (P2, P4). The bank pins the unset values to 0. Should
   the port's default use the edge winds that ICON computes and then loses (P2), or the zeros?
3. The slopes at cells and vertices (`init_vertical_grid_for_les`) do not exist in the repository. The port takes them as plain inputs, so nothing can
   drive the scheme on a model grid until somebody adds them.
4. The list "Places that look wrong or unfinished" is ported as it is. Whether any item should be reported to the ICON developers is not decided here.

## HANDOFF

Stage A is complete on branch `feat/icon2-les_sgs_3d_metric`. Nothing in `packages/` changed.

- Rerun: `sbatch scripts/cluster/icon_physics/build_run_les_sgs_oracle.sbatch` from a clean tree with `WT` set (see its header). It must end with `ORACLE_JOB_DONE`.
  `FIRST_BANK=1` makes a new bank instead; it is needed after any edit of a harness file, because the manifest pins their hashes. RULES.md is not pinned.
- Stage B: new module next to `turbulence/icon_tmx.py`, which stays unchanged, as does `icon_tmx_horizontal.py`. Smagorinsky first (strain rate, viscosities, then the
  diffusion of vn, w and scalars), Deardorff second. Register it in `SPEC_MODULES` directly after `legoesm.atmosphere.physics.turbulence.icon_vdiff`.
- Compare after each routine in the order of `run_oracle.py` (`BEGIN`, `SMAG` or `TKE`, `WIND_DIFFUSION`, `THETA`, `MOIST` or `DRY`): the bank holds the arrays after every step.
- Traps: T2 (`pow`), T5 (a third Thomas order), T8 (weights the other way round, nlev >= 6), T9 (levels left alone), T11 (accumulated profiles), P2 to P4 (pinned zeros and the required argument).
