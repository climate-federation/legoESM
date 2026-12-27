# ICON 3-D LES turbulence with terrain metric terms (Smagorinsky and Deardorff TKE) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `les_sgs_3d_metric`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/atm_phy_les/mo_sgs_turbmetric.f90` (3523 lines, 7 routines) with its code include `smagorinsky_strain_rate.inc`. What it does:
from edge wind, vertical wind, temperature and moisture it computes the strain rate, an eddy viscosity (Smagorinsky with Lilly's
stability correction, or Deardorff's prognostic subgrid TKE) and the diffusion of edge wind, w, theta, qv and qc in all three
directions, with the slopes of terrain-following layers in every gradient and flux divergence. ICON uses it only with inwp_turb 5
or 4 and les_metric = .TRUE.; neither is a default.

Status: stages A (compiled oracle, fixtures, controls, coverage), B (hard-form JAX port, bitwise against the oracle) and C (smooth differentiable default, recorded gaps,
gradient tests, contract, parameter table) are done; codex and GLM reviewed the whole branch in stage D. Nothing in the model calls the port.

## Scope: the routine table

`docs/icon_port/schemes/les_sgs_3d_metric.json`, one row per routine.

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
| `tdma_solver` (TKE only) | the same solver in its default order (T5); not `icon_tdma`, which multiplies by the reciprocal pivot |
| wind at the four vertices of an edge, stress at the edge, velocity gradients along the layers | `icon_tmx_horizontal.py`: `at_vertices` (renamed from `_at_vertices`, vote B2), `normal_component_at_edge`, `velocity_gradient_tensor` |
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
  ICON's own driver, called once from the same inputs, must give the same bytes: it does in all 14 cases
  (in the two `_winds` cases for the 8 arrays that the edge winds do not reach).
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
| `smag_high_ground` | terrain | Exner pressure 0.95 at the ground (1 in all other cases, which hides that factor of the surface heat flux); added in stage B, vote B26 |
| `tke_implicit` | terrain | Deardorff, implicit |
| `tke_explicit` | terrain | Deardorff, explicit, flux profiles on |
| `tke_explicit_below` | terrain | the same with other values in the level below the TKE array: isolates the out-of-bounds read |
| `tke_implicit_winds`, `tke_explicit_winds` | terrain | `tke_implicit` and `tke_explicit` with the edge winds at half levels that ICON's own `smagorinsky_model` computes from the same winds, put into the module arrays that the Deardorff path never sets (P2): the oracle of the port's default for them; added in stage C, vote C8 |
| `tke_edges` | flat | cells with TKE exactly 0, exactly neutral columns, km_min 0.5, a 60 s step (negative TKE is reset) |
| `tke_band` | terrain | stability length within 3 % of the grid length, km_min 52.5 |

Arms reached (counts over 80 columns x 7 interior half levels, 640 cells, 1080 edge or 378 vertex points; MIN and MAX have no branch at `-O0`, so gcov cannot
see them and `run_oracle.py` counts them on the banked arrays; job 11943072). `run_oracle.py fixtures` fails if one of the 42 sides is never reached over the cases together:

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

Banking job 11943072 (commit 81460399c1) made the bank; enforcing job 11943095 (commit f12a99b0f8) ran the committed files against it and ended with `ORACLE_JOB_DONE`. The 816 arrays
(inputs, settings and outputs) of the bank of stage B (job 11942781) are byte for byte unchanged in it, as the 757 of stage A were in that one; stage B added one case, stage C two. The bank has 3.4 MB. Logs:
`/burg-archive/glab/users/pg2328/_icon2_build/les_sgs_3d_metric/logs/oracle-<job>.out`.

- `r8` (`-fdefault-real-8`): `482/482 output arrays bitwise equal -> BITWISE`. Stronger: ICON's object file has the same sha256 with and without the
  flag, so the file holds no default-real literal or variable.
- `cov` (`--coverage`) and `bounds` (`-fcheck=bounds`): `482/482 ... -> BITWISE`. The second one also shows that nothing reads or writes out of bounds
  apart from P3 below, whose array the fixtures extend.
- `undef`: signalling NaN in every local, `p_test_run = .FALSE.`, NaN in the work arrays that the driver allocates without setting them:
  `51 arrays of the Deardorff cases depend on unset memory, none of the Smagorinsky cases -> AS DECLARED`. The list with levels is `banked/undefined.txt`.
  A constant fill of the heap (`MALLOC_PERTURB_`) was tried first and missed the dependence of w, because it cancels in differences.
- `tke_explicit` and `tke_explicit_below` must differ in exactly `diff_tke`, `tke_new` and the levels 1..nlev of `tke_tracer_new`: `RESULT level below the TKE array: changes [...]`.
- the `_winds` cases must differ from `tke_implicit` and `tke_explicit` in exactly `ddt_u`, `ddt_v`, `ddt_w`, `hor_tend_w`, `vn_new`, `w_new`: `RESULT edge winds of the Deardorff path, ...: change [...]`.
- planted failure: one output changed in its last bit is rejected (`RESULT control: one changed last bit is rejected`).
- ICON's driver against the step-by-step run: `BITWISE` in all 14 cases (12 arrays each, 8 in the `_winds` cases; the arrays banked under `km_ic` and `kh_ic` are ICON's `tkvm` and `tkvh`).
- a normal run reads the banked inputs and must reproduce the bank, its manifest (fixtures, harness files, ICON's object file) and the five listings.

## Defects of ICON's Deardorff path at this commit, and how the oracle pins them

These concern `inwp_turb = 4` only; the Smagorinsky path reads no unset memory (control `undef`).

| id | defect | evidence | pin |
|---|---|---|---|
| P1 | `kh_ie` (:63) is never allocated in this module (the flat module allocates its own), but `prognostic_tke` writes it (:1134, :1142) and `diffuse_scalar` reads it (:2855). ICON's driver crashes | probe `kh_ie`: exit 139 (segmentation fault) | the wrapper allocates it before the call (vote Q2) |
| P2 | `prognostic_tke` declares local `vn_ie`, `vt_ie` (:766-767) that hide the module arrays. `diffuse_hori_velocity` and `diffuse_vert_velocity` then use the module arrays, which nobody has set | control `undef`: ddt_u, ddt_v, ddt_w, w change at every level they are set | 0, which is what ICON itself sets when `p_test_run` is on (:149-157). With zeros the parts of the metric terms that use the edge winds at half levels vanish on this path; the parts that use the vertex winds (`u_iv`, `v_iv`) and w stay. The port's default passes the winds that `prognostic_tke` computes and loses (option `deardorff_edge_winds`, vote C7); the two `_winds` cases bank ICON's result with them |
| P3 | `diffuse_tke` reads the full-level TKE at level nlev+1 (:3305-3306 and :3416), outside the array. In ICON that is level 1 of the next block, or of the next tracer | probe `tke_bounds`: "Index '9' of dimension 2 of array 'var' above upper bound of 8" | the fixtures give the array a level nlev+1 with random banked values (`in_tke_tracer[:, 8]`, vote Q4) |
| P4 | `diffuse_tke` reads two unset local values at the lowest half level: `nabla2_ie` at nlev (set for 2..nlev-1, read to nlev) and `km_e` at nlev+1 (then floored by km_min) | control `undef`: TKE at levels nlev and nlev+1 | 0 through `-finit-real=zero` (vote Q3), so `km_e(nlev+1) = km_min` |
| P5 | `diffuse_tke` multiplies the horizontal TKE gradient by the module `km_ie` (:3346), which the driver has just set to 0 (:147): the horizontal TKE flux is 0 at the half levels ICON computes (2..nlev-1; nlev is P4) | read off the code | none needed: defined behaviour, ported as it is |

Vote Q5 (GLM and codex against Claude): the port's Deardorff step takes the level below the TKE array as a REQUIRED argument; it does not hide a choice.

## ICON defects: places that look wrong or unfinished in the source, ported as they are

Read off the code of `src/atm_phy_les/mo_sgs_turbmetric.f90` (line numbers) and its include, not tested against a reference. P1 to P5 above belong to the list. The coordinator collects
them for the user.

- `smagorinsky_strain_rate.inc:81, 93, 102`: ICON's own notes "todo: vertical metric term multiplicator is missing" (D_13, D_23, D_33).
- The same file: the slope term of D_12 is subtracted, that of D_22 (:90-91) and D_23 (:98-100) along the same direction is added.
- `diffuse_hori_velocity`: the "divergence" of the slope term is D_11 + D_12 + D_13 (:1460), not D_11 + D_22 + D_33. Explicit scheme: the lower
  flux uses `inv_ddqz_z_half_e` at jk, not jk+1 (:1531); at the top and lowest level the vertical momentum flux is counted twice (:1572-1595,
  :1607-1653), at the lowest level with `km_ie` of level 1 (:1635) and with a slope factor that multiplies only one of two w values (:1613-1615).
- `diffuse_vert_velocity`: the outward normal flux divides by the full distance between cells (:2103), the inward one by half the vertex
  distance (:2121); the tangential flux to vertex 2 takes `inv_ddqz_z_half_v` at jk-1 (:2167), that to vertex 1 at jk (:2186).
  ICON marks :2165 and :2184 with "check orig. code"; both divide by `edge_vert_length`.
- `diffuse_vert_velocity`, implicit: the matrix has (slopes + 2) (:2328-2336) where the explicit form has 2 (1 + slopes) (:2291-2301).
- `diffuse_vert_velocity`, explicit: the fluxes contain the divergence part of the stress, - Km div/3 (:2285-2289), and the tendency adds the same Km div/3 back (:2299-2300). Without slopes the divergence part cancels; the implicit
  form keeps it (:2342-2343).
- `diffuse_scalar`: one of the slope terms, `metric_tend_e`, is set to 0 at the lowest level (:2822), while the slope part of the horizontal gradient stays (:2855-2862); the explicit scheme leaves out the tangential slope at the top and lowest level.
- `diffuse_scalar`, Deardorff: the slope terms use Km/Pr (`km_ie`, :2793-2806), the gradient flux next to them uses Kh (`kh_ie`, :2855).
- `diffuse_tke`: the implicit matrix has the factor 2 (slopes + 2), twice that of the explicit form on flat layers; its row 2 subtracts c(jc,1),
  which is 0, instead of c(jc,2) (:3481), so the matrix is not diagonally dominant: with s = 4 K dt / (rho dz^2) at full levels 2 and 3, flat uniform layers give a second pivot
  proportional to 1 + s2 + s3 - s2^2, which can be 0 for any s2 above about 1.6 (codex's example: rho = dz = dt = 1, K 0.5 and 0.25); ICON then divides by 0; the explicit form divides by the full-level thickness (:3420).
  The last row takes the TKE below the lowest half level as 0, with half the coefficient of the other rows on flat layers and without slopes (:3499-3501); the explicit form reads the array there (P3).
- `prognostic_tke`: Km = 0.1 l sqrt(e) (:1096) has no density, while every flux and matrix that uses Km and Kh divides by it and Smagorinsky's Kh has it (:618). So the
  coefficient of every flux of the Deardorff path lacks a factor rho. The flat module does the same (`mo_sgs_turbulence.f90:1067`).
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

So the same kind of loss as in TMX does occur on terrain. The coordinator's answer (2026-12-24): the conserving default is the user's exemption for TMX only, so this port keeps ICON's
form in the hard limit and in the default, without a correction and without a setting. The loss is recorded here, in the module docstring and in `__physics_contract__`; the user decides before any wiring.
The smooth default loses the same: over the 13 moist cases and both species the ratio of the table changes by at most 6e-5 (qv of `smag_band`), and on flat layers it is 1.4e-14 or less (job 11943280).

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_les_metric.py`. Existing files changed: the helpers `_at_vertices` of `icon_tmx_horizontal.py` (stage B) and `_sqrt0` of
`icon_tmx.py` (stage C) lost their underscore, and `param_collector.SPEC_MODULES` has one more line.

| ICON | port |
|---|---|
| `drive_subgrid_diffusion_m` | `les_metric_step` (surface fluxes, metrics and grid are inputs; for Deardorff the edge winds of the wind diffusion are the option `deardorff_edge_winds`, P2) |
| winds at vertices and half levels (:351-397, :831-887) | `interpolate_winds` |
| `smagorinsky_strain_rate.inc`, the three accumulation loops | `strain_rate`, `strain_at_half_levels` |
| `smagorinsky_model` from :588 | `smagorinsky_viscosity` |
| `prognostic_tke` from :1030 | `prognostic_tke`, with `diffuse_tke` called before it |
| MAX, MIN and IF on the model state | `_max`, `_min`, `_floor_below_top`, `_reset_negative`, `icon_tmx.stability_term_classic` |
| `diffuse_hori_velocity`, `diffuse_vert_velocity`, `diffuse_scalar`, `diffuse_tke` | the same names; the parts of the wind equations are `_vn_horizontal`, `_vn_vertical_explicit`, `_vn_vertical_implicit`, `_w_horizontal` |

Searched before writing (over `packages`), besides the greps of stage A: `grep -rnE "def [a-z_]*(horizontal|area|global)_?(weighted)?_?mean"` found area-weighted means that also average over the levels
(`diagnostics/energy_budget.py`) or belong to other grids, so the one-line `_horizontal_mean` is new; `grep -rn "icon_tdma"` led to `thomas_solve`, whose two orders cover both ICON solvers;
the Deardorff closure of `_future/tke_sgs_plane.py` lives on a plane grid and has 0.51 where ICON has 0.74: only its names for the constants are reused.

Comparison: `port/compare_port.py` calls `les_metric_step` once per case at `ICON_LES_METRIC_HARD_LIMIT` (the two `_winds` cases with the interpolated edge winds) from the banked inputs and compares every banked array. Condition of "bitwise": the XLA flags
`--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`, 64-bit, eager execution, the C library's `pow` (T2) and a cell-by-cell sum in the horizontal mean (T12).

| run | result |
|---|---|
| all 14 cases (job 11943278) | `486/487 items bitwise, 1 equal but for the sign of zero, 0 differ` |
| the hard form as shipped: no flags, no hooks (job 11943279) | `427/487 items bitwise, 1 equal but for the sign of zero, 59 differ`; largest difference 1.3e-12 of the array's largest value (`ddt_temp` of `smag_rest`) |
| 19 mutants, one changed operation each (job 11943281: `25 passed`) | every one gives a difference, in exactly the arrays the test lists |
| sweep of all single changes, stage B (jobs 11942914 to 11942921, `port/mutation_sweep.py`) | 1064 of 1077 mutants found; the 13 others are explained below |
| the same for the 8 functions that stage C changed or added (jobs 11943207, 11943208, 11943209, 11943699) | 237 of 248 mutants found; the 11 others are explained here and under "Switches" |

The bank holds 466 arrays from the 14 cases (and 16 from the metric set-up). `mech_prod` and `bruvais` (7 cases) and the TKE tracer (7 cases) count twice, once for the levels ICON sets and once
to check that it left the others alone: 487 items. The one array
with another sign of zero is `vt_ie` of `smag_rest` (air at rest): ICON adds terms that are all -0.0, `operators_icon.nsum` starts from +0.0 (vote B11). No later array sees it.

The first three ran on commit e900deebe9, the sweep of stage B on dcbe3f59db (no function outside those 8 changed after it), that of stage C on b5312792bf and 3610e8a249. Logs `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/les_sgs_3d_metric/b_<name>_<job>.log`. The sweep changes one operator, number or index of the port at a
time and runs the cases until one array differs. What it did not find:

| survivors | why |
|---|---|
| 3: `* tan` to `/ tan` in tangential slope terms | equal: the tangent orientation is +1 or -1 |
| 3: the tangential wind difference at the model top (:1589) | a gap of the bank: it is multiplied by the slope of the model top, 0 in both metric sets (UNCOVERED) |
| 1: viscosity of half level nlev+1 instead of nlev in the last explicit row (:1607) | equal: ICON copies one to the other |
| 2: index 1 instead of 0 in an array with one column | equal: JAX clamps the index |
| 4: the divisor where the air is not stable; the first sub-diagonal, which no solver reads; two in the check of the number of levels | equal, or not arithmetic |

Left out or not returned, with the reason:

- The horizontal gradient flux of TKE (P5): ICON multiplies it by an array that its driver has just set to 0, so it is 0 in every ICON run and could not be compared (vote B7).
- `mech_prod` and `bruvais` at the first and last half level: ICON does not set them, the port returns the interior levels only (vote B5).
- Fewer than 6 levels: ValueError (T8, vote B6).

A crash of the compiler, not of the port: under the two XLA flags, jaxlib 0.9.1 on the CPU dies (segmentation fault) while compiling a scatter of one scalar,
`x.at[0, 1].set(0.0)` (jobs 11942445 and 11942460). The port builds the flux profiles without it.

## Translation rules

From the oracle object (`banked/minmax_sites.txt`, `banked/libm_calls.txt`) and gfortran's expression trees (`<build out>/tree/`).
The rules T1-T18 of `../aes_tmx/RULES.md` apply to the shared kernels. Evidence for every rule is the comparison above; the audit records follow the table.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `x**2` (include :107-108) | six sites; integer exponent | `x*x`; there is no libm call in the strain rate |
| T2 | `(ddqz_z_half*area)**0.333333_wp` (:1064) | the only `pow` of the file; real(8) exponent with six digits | glibc `pow` hook; not `cbrt`, not 1/3. Depends on the grid only |
| T3 | `MAX(0, x)` under the root (:620) | 1 site | `maxsd`: `(x > 0) ? x : 0`, so -0.0 gives +0.0; `fmax_gf10(x, 0)` |
| T4 | `MAX(km_min, y)`, `MIN(l_grid, l_stable[, 1.8 dz])` | 13 sites. Element-wise forms (:666, 685, 706, 721, 1118, 3260): `(km_min > y) ? km_min : y`; array forms (:1139-1142, 3277): `(y > km_min) ? y : km_min`; MIN left to right in ICON, the port takes MIN(l_grid, 1.8 dz) first (vote C3), which returns the same operand | the orders differ only for NaN and signed zero, which no fixture produces |
| T5 | `tdma_solver` (iconmath, :3507) | TKE only; pivots well above 1.2e-38 | `m = b - c'a`, `c' = c/m`, `d' = (d - d'a)/m`: the default order of `thomas_solve`, whose guard of 1.2e-38 on the pivot rounds away for pivots of 1/dt or more |
| T6 | sums and products as written | everywhere | left to right; note the factor order of every flux, for example `- 2/3 * (...) * inv_dz * slope` |
| T7 | loop index after the loop (:1642-1652, `jk` = nlev) | explicit scheme, lowest level | level nlev |
| T8 | strain at half levels accumulated in three loops (:430-520) | nlev >= 6 (below that the top and bottom loops overlap and count levels twice) | half level k = `wgtfac_e(k)*D(k-1)` first (the level above), then `+ (1-wgtfac_e(k))*D(k)`. These weights are the other way round than in `vn_ie` and in the repository's `full_to_half`, which cannot be used here; the top and lowest half level start from 0 and add three terms in loop order |
| T9 | levels ICON does not set | `mech_prod`, `bruvais` at the first and last half level (the fixtures start them at -999, banked as `in_mech_prod` and `in_bruvais`, so the output shows -999 there); `ddt_w` at the first and last half level, except that `p_test_run` clears the whole array (:2025-2028); `diff_tke` there | keep the previous value; `diff_tke` and `hor_tend_w` are banked only at the levels ICON sets |
| T10 | pentagon vertices | ICON repeats a valid index with coefficient 0 | the repository pads with -1 and masks; `run_oracle.py: _index` substitutes the last valid index |
| T11 | flux profiles are added to what is already there: theta, qv, qc at all half levels (:3151-3168); u and v at half levels 2..nlev+1 only, half level 1 is set to 0 (:1936-1947) | `sampling` on; off leaves them untouched | the fixtures start the profiles at random non-zero values (`in_profiles`) and bank them in both states |
| T12 | `levels_horizontal_mean`: sum over cells in index order | diagnostics only; one block, no MPI | `jnp.sum`, whose order JAX does not promise; the comparison swaps in a cell-by-cell sum (`_cell_sum`, vote B15) |
| T13 | `fac*(n1*g1 + n2*g2 + n3*g3 + m1*e1 + m2*e2 + m3*e3)` (:2919, :3377) | six terms, left to right | one `nsum` over six neighbours; adding a divergence and a cell mean rounds differently |
| T14 | terms that ICON writes as `2*x*y*z` where the shared kernel has `x*y*z` | factor 2 only | `2*(x*y*z)` is the same number |

Audit records (source spans are in the table; the evidence is the bitwise comparison unless something else is named):

| id | what it assumes | what shows it | when it fails |
|---|---|---|---|
| T1, T6, T14 | no fused multiply-add, no reassociation | the as-shipped run differs in the last bits | with other compiler flags |
| T2 | the C library's `pow` is glibc's | the four Deardorff viscosities and the TKE are bitwise; only reached through `l_grid` | with XLA's own `pow` the last bit may differ |
| T3, T4 | no NaN, km_min > 0 | disassembly of 14 sites; both sides of every floor are reached | a NaN input: the two operand orders then give different results, as in ICON |
| T5 | pivots much larger than 1.2e-38 | `tke_implicit`, `tke_edges`, `tke_band`; mutant `tke_solver_order` | row 2 is not diagonally dominant (see "ICON defects"): at a pivot of exactly 0 ICON gives infinities, the shared solver clamps the pivot to 1.2e-38 |
| T7, T8 | nlev >= 6 | mutants `strain_half_weights`, `vn_explicit_level`; eight levels only in the bank | nlev < 6 raises |
| T9 | the caller does not need the outer half levels | the comparison checks that ICON left them at the start value | - |
| T10 | padding slots carry index -1 | the 12 pentagon vertices are in the bank | - |
| T11, T12 | one block, index order | `smag_implicit`, `tke_explicit`, `tke_explicit_below`; mutant `profile_wind_top` | several blocks or MPI ranks change the order of the sum in ICON too |
| T13 | the two sets of neighbours are the same three edges | mutant `scalar_two_sums` (a divergence plus a mean) is not bitwise | - |

## Switches (stage C, RULE 5)

The default is smooth: every MAX, MIN and IF on the model state has a C1 form with a relative band of 1 %, or is listed under "Kept exact" below; the points where a relative band has no width are under "Kinks that stay". `ICON_LES_METRIC_HARD_LIMIT` (all widths 0 and
`deardorff_edge_winds = "zero"`) is ICON's form. Gaps are the largest |smooth - hard| over the levels of a column, over the largest |hard| of that array in the case (job 11944556, `port/smooth_gaps.py`); every gap above 1e-12 is
stored by case, array and column in `tests/atmosphere/icon_les_metric_smooth_gaps.json`; what is not in it is at most 1e-12. "Gap of the switch" is what the switch itself returns when only it is smooth.

| site | ICON | smooth form | width field | largest gap of the switch | banked columns in the band |
|---|---|---|---|---|---|
| :620 | `SQRT(MAX(0, x))`, x = shear/2 - N2/Pr | `stability_term_classic` (shared with TMX): cubic bridge from 0 at x <= 0 to sqrt(x) at x = width (shear/2 + abs(N2/Pr)) | `positive_part_rel_width` | 0.059 in `smag_band`, 0.015 in the others | 46 |
| :666, :685, :706, :721 | `MAX(km_min, .)`, Smagorinsky, 4 places | `max_rel`: C1, never below the MAX, exact outside abs(a-b) < width (abs(a)+abs(b))/2 | `limiter_rel_width` | 4.6e-4 | 43, 11, 53, 37 |
| :1118, :1139, :1140, :1141, :1142 | `MAX(km_min, .)`, Deardorff, 5 places | the same; half level 1 stays exact, its operand is km_min itself | `limiter_rel_width` | 5.7e-4 | 3, 5, 2, 6, 6 |
| :3260 | `MAX(km_min, .)` of the old viscosity in `diffuse_tke` | the same | `limiter_rel_width` | 4.6e-5 | 4 |
| :1075, :1078 | `MIN(l_grid, l_stable[, 1.8 dz])` | `min_rel(min(l_grid, 1.8 dz), l_stable)` in stable air: the part that depends on the grid only is taken first and stays exact | `limiter_rel_width` | 2.1e-3 | 65 |
| :1092 | `IF (tke_new < 0) tke_new = 0.1 tke_old` | `s tke_new + (1-s) 0.1 tke_old`, s = C1 step of tke_new over 0 .. width * size, size = root of the sum of squares of the old TKE and of dt times each of the five budget terms; ICON's form where size is 0. At tke_new = 0 exactly it gives 0.1 tke_old, ICON 0 | `comparison_rel_width` | 2.0e-3 | 1 |

Whole step, largest gap over the 14 cases:

| field at its default, the others hard | `km_ic`, `kh_ic` | largest of `km_c`, `km_iv`, `km_ie`; `kh_ie` | `ddt_u`, `ddt_v`, `ddt_w` | `hor_tend_w` | `ddt_temp`, `ddt_qv`, `ddt_qc` | `tke_new`, `tke_full_new` |
|---|---|---|---|---|---|---|
| `positive_part_rel_width`, `smag_band` | 0.28, 0.28 | 0.29; - | 0.16, 0.19, 0.35 | 0.64 | 0.40, 0.56, 0.44 | - |
| the same, the four other cases it touches | 0.018, 0.018 | 0.024; - | 0.0023, 0.0033, 0.0077 | 0.014 | 0.010, 0.0045, 0.0066 | - |
| `limiter_rel_width` | 0.0017, 0.0029 | 0.0017; 0.0029 | 3.8e-4, 4.8e-4, 7.7e-4 | 0.0013 | 0.0021, 0.0012, 0.0011 | 1.7e-5, 1.7e-5 |
| `comparison_rel_width` | 0, 0 | 0; 0 | 0 | 0 | 0 | 0.0020, 0.0027 (one column) |
| `deardorff_edge_winds` | 0, 0 | 0; 0 | 0.11, 0.17, 0.47 | 0.53 | 0 | 0 |

`smag_band` was built to sit on the switch: 40 of its 80 columns have N2/Pr within 3 % of half the shear term, so their viscosity is largely made inside the band. The numbers are rounded. The flux profiles differ by up to about 0.0012, the new winds `vn_new` and `w_new` by about 0.0016 and 0.0069, `diff_tke` by about 3.9e-6.

Invariants. Kept: viscosities at or above km_min, TKE at or above 0 (`test_floors_hold_and_tke_stays_positive`, all cases). None is weakened. Water: see "Water budget".

Kept exact at the default. `test_no_other_choice_on_the_state` compares the source with this list and fails if a comparison, or a call of one of the usual JAX functions for MAX, MIN, sign, rounding and selection, is added without a switch helper:

- `IF (dthvdz > 0)` (:1067): with TKE, `l_stable = 0.76 sqrt(e/N2)` grows without bound as N2 falls to 0, so the MIN does not act on either side of the test; without TKE there is neither viscosity nor
  dissipation. Test: `test_neutral_air_has_one_derivative` (20 exactly neutral columns, some levels without TKE).
- `MAX(km_min, km_e)` in `diffuse_tke` (:3277): its operand is a mean of values that :3260 has floored already, so it acts on the two levels ICON leaves at 0 and on round-off. The first version smoothed it: that added
  0.25 % of km_min wherever both cells were at the floor (222 edge columns, job 11943038), without any state near a switch. Vote C13, test `test_ties_of_constants_are_not_shifted`.
  The first floor (:3260) is smooth (vote D1). The bank feeds it arbitrary old viscosities, also below km_min. In a run they are the last step's result, which is floored already: where both half levels sit on the floor
  (next to each other at 257 points of the result of `tke_band`, 37 of `tke_edges`), the smooth MAX then adds 0.25 % of km_min to the viscosity of the TKE diffusion.
- `MIN(l_grid, 1.8 dz)`: grid only. Selections by closure, vertical scheme, dry, sampling, scalar: static.

Kinks that stay. The bands are relative to the terms compared, so they have no width where all of these terms are 0 at once (vote D2, test `test_kinks_stay_where_every_term_is_zero`):

- :620 in neutral air without shear: with N2 = 0 the root is |S|, the size of the shear, also at the default, and so is the diffusivity `kh_ic` made from it (the viscosities sit on their floor there). TMX has the same kink.
- :1092 in a cell without TKE where all but one budget term are 0: the new TKE is MAX(0, dt times that term), as in ICON.
- In 32-bit, the squares under the root that gives the size of the budget underflow when all terms are below about 1e-19 m2/s2; ICON's hard form is then used (vote D3).

At a TKE of exactly 0, and at a stability term of exactly 0, the true derivative of the square root is infinite; it is taken as 0 (`icon_tmx.sqrt0`, vote C6), as in the TMX and TKESV ports.

Tests per switch: hard limit bitwise (`test_icon_les_metric_oracle.py`); recorded gaps (`test_gap_of_the_step_is_the_recorded_one`, `test_gap_of_every_switch_alone_is_the_recorded_one`); `check_grads` at banked
points inside the band, with a derivative that is finite and not 0 (`test_gradient_through_the_switch`, `test_gradient_through_the_reset_of_negative_tke`). Whole step: `check_grads` in 4 cases, finite derivatives with
respect to every state input in all 14, jit equals eager in 4, float32 in 4.

Are these tests able to fail? 20 planted changes of the smooth form, one at a time in a private copy of the tree (jobs 11943365 to 11943368 on e900deebe9, 11943700 on 3610e8a249; 20 lines `MUTANT <name>: FOUND by ...`), each found by the test meant for it:

| planted change | found by |
|---|---|
| band of the TKE reset relative to the old TKE only; root or floors hard at the default; default width of the limiters 0.02 | recorded gaps |
| floor 1 % too low; no reset of negative TKE | `test_floors_hold_and_tke_stays_positive` |
| smooth MAX at half level 1, or on the second floor of `diffuse_tke` | `test_ties_of_constants_are_not_shifted`, `test_no_other_choice_on_the_state` |
| smooth MIN also in unstable air; a jump of the stratification at neutrality | recorded gaps, `test_neutral_air_has_one_derivative` |
| plain square root of the TKE | finite derivatives (cells without TKE), float32 |
| no gradient through the TKE in `prognostic_tke`; derivative of the reset off by 1e-3; no gradient through the floors | `test_gradients_of_the_step_at_the_default`, `test_gradient_through_the_reset_of_negative_tke`, `test_gradient_through_the_switch` |
| edge winds always zero; option not checked | gaps and `test_the_edge_wind_option_reaches_the_winds_only`; `test_bad_setting_raises` |
| sign of the surface heat and moisture flux, of the surface stress; a spurious shear of 1e-9 m/s; a 64-bit constant | `test_surface_fluxes_have_icons_sign`, `test_water_is_conserved_on_flat_layers_only`; `test_air_at_rest_stays_at_rest`; float32 |

Sweep of single changes at the hard limit, repeated for the functions of stage C: 6 survivors are new. `_max` and `_min`: the test `w == 0` changed to `w == 1` leaves `max_rel` and `min_rel` at width 0, which are the hard MAX and MIN.
Three in `_reset_negative` and one in `prognostic_tke` (the factor dt of the budget terms) change what only the smooth form reads; the gap table and the gradient tests see it. The 5 others are in the table of stage B.
The first run of `diffuse_tke` (job 11943285) had run out of memory for compiled code and counted that as "found"; the tool now stops on such an error, and job 11943699 is the valid run. The logs of stage B hold no such error.

Existing code touched: the helpers `_sqrt0` of `icon_tmx.py` (5 lines) and `_at_vertices` of `icon_tmx_horizontal.py` (4 lines) lost their underscore, no operation changed (tests of both modules: job 11943144, `75 passed`; every test file that imports them: job 11943967, `622 passed, 2 skipped`), and `param_collector.SPEC_MODULES` has one more line.

## UNCOVERED

- Port: the slope of the model top. `ddxn_z_half_e` at half level 1 is 0 in both metric sets, as on every ICON grid (the top is flat), so the tangential wind difference that multiplies it in the explicit
  wind scheme (:1588-1589) could be anything; it was checked against the source by reading only. The sweep of single changes
  (section "The port") found one other term of this kind, the Exner pressure at the ground in the implicit solve (:3092); the case `smag_high_ground` was added for it.
- Port: any number of levels but 8, and time steps large enough for the zero pivot of `diffuse_tke`.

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
| Q20 | km_min of `tke_band` 52.5 instead of 40 (A) or other (B) | A | A | A | A |
| Q21 | the gate asks for at least 1 point per switch side over all cases (A) or more (B) | A | A | A | A |
| Q22 | flux profiles start at random non-zero values, banked with sampling on and off (A) or other (B) | A | A | A | A |
| Q23 | `mech_prod`, `bruvais` start at -999, the moisture tendencies at 1 (A) or other (B) | A | A | A | A |
| Q24 | the synthetic fields as in `fixtures.py`: seeds 1 to 10 with separate streams, 40 m hill amplitude, layer stretching, wind, theta, moisture, surface flux and TKE amplitudes (A) or other (B) | A | A | A | A |
| Q25 | five builds, none optimised (A) or other (B) | A | A | A | A |

Q13 to Q19 were built first and voted afterwards, in the harness review.

Q20: 40 had failed the new gate. 52.5 was then picked by scanning floors from 40 to 80 in steps of 0.5 over the banked arrays; only 52.5, 53 and 57 give all five
Deardorff floors at least one point within 1 % above. So the choice was made after seeing the counts, and the margin is thin (one point for km at vertices).

Stage B, asked before the port was committed (GLM saw the text only, codex the repository):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | names `icon_les_metric.py`, `IconLesMetricConfig` (A) or other (B) | A | A | A | A |
| B2 | rename `_at_vertices` in `icon_tmx_horizontal.py` to `at_vertices` and import it (A) or write the gather again (B) | A | A | A | A |
| B3 | settings as strings that are checked (A) or ICON's integers (B) | A | A | A | A |
| B4 | one `LesMetrics` tuple with ICON's names, plain inputs (A) or other (B) | A | A | A | A |
| B5 | `mech_prod`, `bruvais`: interior levels only (A), old arrays in and full arrays out (B), zeros at the ends (C) | A | A | B | A |
| B6 | fewer than 6 levels raise (A) or ICON's double counting is reproduced (B) | A | A | A | A |
| B7 | the TKE gradient flux that is always 0: left out and listed (A) or ported with an argument that is 0 (B) | A | A | B | A |
| B8 | TKE solve by the shared solver's default order (A) or a new order in the shared solver (B) | A | A | A | A |
| B9 | optional argument `profiles`, None = no sampling (A) or other (B) | A | A | A | A |
| B10 | the Deardorff step passes zero edge winds, as the oracle (A) or other (B) | A | A | A | A |
| B11 | shared stencil sums; sign of zero counted apart and pinned (A) or separate sums (B) | A | A | A | A |
| B12 | the test runs the comparison in a subprocess with fixed flags, and mutants (A) or other (B) | A | A | A | A |

Built first and voted in review round 1 of stage B:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B13 | Deardorff's c_k, c_eps_0, c_eps_1, stable_length_coeff and the 1.8 of the lowest level are config fields; 0.333333, 1e-5 m and the reset factor 0.1 module constants (A), all constants (B), all fields (C) | A | A | A | A |
| B14 | containers `LesState`, `LesMetrics`, `LesWinds`, `LesViscosity`; the step returns one dict with ICON's names, intermediates included (A) or other (B) | A | A | A | A |
| B15 | horizontal mean: plain sum, ICON's order swapped in by the comparison (A) or a loop over cells (B) | A | A | A | A |
| B16 | stability length: divide by 1 where the air is not stable and select afterwards (A) or other (B) | A | A | A | A |
| B17 | mutants with the exact set of arrays they change (A) or other (B) | A | A | A | A |
| B18 | the ValueError tests are enough for stage B (A) or more (B) | A | B: a dry case, other settings | B: precision isolation, nonzero top slope | B: precision test added; dry and other settings were banked already; the top slope is under UNCOVERED |
| B19 | profile columns u, v, theta, qv, qc (A) or other (B) | A | A | A | A |
| B20 | Deardorff returns `vn_ie`, `vt_ie` as computed for the strain rate, although the wind diffusion uses zeros (A) or other (B) | A | A | A | A |
| B21 | TKE solve in the shared solver's default order: accept (A) or other (B) | A | A | A, with the corrected statement on pivots | A |

Voted in review round 3 of stage B:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B22 | the sweep is a committed tool with its result here, not run by the test suite (A) or other (B) | A | A | A | A |
| B23 | slope of the model top: leave under UNCOVERED (A) or bank a case with a tilted top (B) | A | A | A | A |
| B24 | pivot of exactly 0, infinities in ICON and a clamped number in the shared solver: leave as a known limit (A) or other (B) | A | A | A | A |
| B25 | the precision test loads the comparison in a small Python process (A) or other (B) | A | A | A | A |
| B26 | Exner pressure of 1 at the ground in all fixtures: leave under UNCOVERED (A) or bank one case with 0.95 (B) | B | B | B | B |

Stage C, asked while the first version was being written (GLM saw the text only, codex the repository):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | three width fields with the names of the other ICON ports, 0.01 each, limiter < 2 and positive part <= 1 (A) or other (B) | A | A | A | A |
| C2 | floors by `max_rel`, never below km_min; hard where the operand is a constant (A) or other (B) | A | A | A | A |
| C3 | mixing length: static cap first, then one smooth MIN (A) or each MIN smoothed (B) | A | A | A | A |
| C4 | `dthvdz > 0` without a width, stated and tested (A) or blended over a width in N2 (B) | A | A | A | A |
| C5 | reset of negative TKE: band relative to the root of the sum of squares of the budget terms (A) or to the old TKE (B) | A | A | A | A |
| C6 | `sqrt(e)` at e = 0 has derivative 0; `_sqrt0` of `icon_tmx.py` made public (A) or written again (B) | A | A | A | A |
| C7 | edge winds of the Deardorff path: option `deardorff_edge_winds`, default "interpolated", hard limit "zero" (A) or default "zero" (B); the coordinator had voted A | A | A | A | A |
| C8 | evidence for "interpolated": the same functions are bitwise with Smagorinsky (A) or two more oracle cases (B) | B | A, B "if cheap" | B | B |
| C9 | gap table per case, output and column, over the array's largest value, each field alone and all, plus every switch alone (A) or other (B) | A | A | A | A |
| C10 | Prandtl number, km_min and Deardorff's coefficients excluded from training until wiring (A) or tiers now (B) | A | A | A | A |
| C11 | contract "conserves": none, with the measured text (A) or other (B) | A | A | A | A |
| C12 | direct tests: rest, sign of the surface fluxes, water on flat layers, floors and TKE >= 0, jit, float32 (A) or other (B) | A | A | A | A |
| C13 | second floor of `diffuse_tke` (:3277): hard (A) or smooth as at first (B) | A | A | A | A |
| C14 | gradient checks: step 1e-7; tolerance 1e-7 per switch on values of size 1, 1e-5 for the whole step (a tenth of each passes too); derivative finite and not 0; finite derivatives in all cases by one reverse pass with ones (A) or other (B) | A | A | B: every output by itself, a pass with ones checks only the sum | A; a NaN or an infinity in one term stays in the sum |
| C15 | the reset has one banked point in its band: 5 constructed points in its gradient test (A) or more banked cases (B) | A | A | A | A |
| C16 | neutral air: slopes agree at the smaller step (A) or stricter (B) | B | A | B: both steps, and compare with the neutral values | B, done |
| C17 | direct tests: water 1e-12 on flat layers, the recorded loss 2.37e-3 within 1 % on terrain, floors, jit against eager 1e-10, rest exactly 0, signs, float32 (A) or other (B) | A | A | A | A |
| C18 | test that lists every hard comparison and selection of the source: keep (A) or drop (B) | A | A | A | A |
| C19 | sweep of single changes repeated for the 8 changed functions (A) or for the whole module (B) | A | B | A | A |
| C20 | points of the switch gradient tests: where smooth and hard form differ by more than 1e-9 of the value, at most 6 per case, relative changes of every operand (A) or stricter (B) | B | A | B: no empty sample, and operands of 0 need another change | B: the test refuses an empty sample and an operand of 0 |
| C21 | seeds 0 and 1 of numpy's generator (A) or other (B) | A | A | A | A |
| C22 | sign test: 50 W/m2 more heat and moisture flux, 0.1 N/m2 more stress, 4 cases (A) or other (B) | A | A | A | A |
| C23 | file names, `WIDTH_FIELDS`, `ICON_LES_METRIC_HARD_LIMIT` (A) or other (B) | A | A | A | A |
| C24 | the sweep stops on errors of the compiler or the runtime (A) or other (B) | A | A | A | A |

C13 to C24 were built first and voted afterwards.

Stage D, asked in the review rounds of the whole branch; built first and voted afterwards:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | first floor of `diffuse_tke` (:3260), whose operand in a run is a mean of floored values: smooth, and said so (A) or hard (B) | A | A | A | A |
| D2 | kinks where all terms vanish at once: keep, state and pin with a test (values 1e-3, 1e-9 and 0 of both signs, tolerance 1e-12) (A) or an absolute floor with units under the widths (B) | A | A | A | A |
| D3 | 32-bit underflow of the size of the TKE budget: keep and state (A) or a scaled norm (B) | A | A | A | A |
| D4 | gap table of every array of the step, 12652 entries, 262 kB (A) or of the ten arrays of before (B) | A | A | A | A |
| D5 | test of hard choices: longer list of names and a pattern for static comparisons, with `w == 0` accepted everywhere (A) or only in `_max` and `_min` (B); generic module names removed first | B | A | B | B |

Not votes but the coordinator's answers of 2026-12-24: no conserving correction and no setting for one; the hard form is the bank (zeros); slopes stay plain inputs;
ICON's defects are ported and listed.

## Review of stage B

Round 1, codex on commit 5c4ff255c3, GLM on the module of commit ac3416f69c (pasted): both FIX.

| from | finding | outcome |
|---|---|---|
| codex | loading `compare_port.py` in the test switched 64-bit on for the whole test process | fixed: only its `main` does; test added |
| codex | T5 claimed safe pivots for every time step; ICON's row 2 has 1/dt alone on the diagonal, so a pivot can be exactly 0 | right: T5, the module's KNOWN LIMITS and "Places that look wrong" corrected |
| codex | the tangential wind difference at the model top is multiplied by a slope that is 0 in both metric sets | right: listed under UNCOVERED; it is 0 on every ICON grid |
| codex | "every expression keeps the Fortran evaluation order" is too strong (T14, profile mean) | fixed |
| codex | the log of the first mutant run shows `scalar_top_slope` not found | right: on `smag_explicit` the scalar diffusivity is 0 at half level 2 (stable air). The mutant now runs on `tke_explicit` and is found |
| GLM | the vertex winds `u_iv`, `v_iv` should be zero for Deardorff too | does not hold: ICON sets them on this path (:884-887), and the three terrain cases with Deardorff are bitwise with them |
| GLM | does the cap 1.8 dz of the lowest level bind anywhere? | yes, below both lengths at 14 to 18 points per terrain case (table of the switches), and the mutant `tke_surface_cap` is found |
| GLM | `mech_prod`, `bruvais` exist for Smagorinsky only; the docstring did not say so | fixed |
| GLM | the implicit wind solve uses the default Thomas order | does not hold: it passes `icon_tdma` |
| GLM | bank a dry case and one with other settings | the bank has them: `smag_dry_floor` is dry, with Prandtl 0.7 and km_min 20 |

Round 2 on commit 59867dfcf7, codex only (the request to GLM was still queued and was withdrawn for round 3): FIX.

| from | finding | outcome |
|---|---|---|
| codex | the zero pivot has no upper bound in 4 K dt / (rho dz^2), the text gave 2.4 | right: the condition is stated instead |
| codex | a missing density in the coefficient does not scale an implicit solution by rho | right: reworded |
| codex | the explicit form of the surface Exner factor did not survive the sweep, only the implicit one | right; the new case `smag_high_ground` closes the implicit one |

Round 3 on commit f9b1ef7e55: codex SHIP, GLM SHIP. Small remarks only:

| from | finding | outcome |
|---|---|---|
| codex | `smag_high_ground` also differs from `smag_implicit` in having no flux profiles | right; it does not touch the mutant, which changes `ddt_temp` alone |
| codex, GLM | the solver's guard acts on the size of the pivot, below 1.2e-38, not only at exactly 0 | comment in the module corrected; T5 has the number |
| GLM | the sweep had run on two commits | rerun on one commit, same count |
| GLM | why `scalar_top_slope` runs on `tke_explicit` | see round 1 |
| GLM | `--mutant all --case X` ignores X | no change: each mutant names its own case |

After round 3 the module was only wrapped to 100 columns (commit dcbe3f59db): the comparison and the sweep give the same counts as before. No reviewer has read that commit.

## Review of the whole branch (stage D)

Round 1 on commit 022fe6082e (tests, comparison and rule checks: jobs 11943962 to 11943967): codex FIX, GLM SHIP for the module and FIX for the tests and records.

| from | finding | outcome |
|---|---|---|
| codex | the reset of negative TKE is not C1 where the old TKE and all budget terms but one are 0; the root of the stability term is abs(shear) in neutral air at rest | right: a relative band has no width there. Listed under "Kinks that stay" and in the docstring, pinned by `test_kinks_stay_where_every_term_is_zero` (vote D2) |
| codex | in 32-bit the squares in the size of the TKE budget underflow for a TKE of 1e-23 m2/s2, and the hard form acts | right, and listed (vote D3) |
| codex, GLM | the gap table had 10 of the arrays of the step, the text said all | the table now has every array that differs (vote D4): 12652 entries instead of 6477, the old ones unchanged (job 11944556) |
| codex | `smooth_gaps.py` called its hard run bitwise with ICON, though it does not swap in ICON's `pow` and sum | text corrected |
| codex | largest gap of the profiles is 0.00123, not at most 0.0012 | the numbers are now called rounded |
| GLM | the test of hard choices misses `jnp.less` and the like, and takes any comparison that starts with `cfg.` for static, also `cfg.km_min > km_e` | right: more names, and static comparisons must match a pattern (vote D5) |
| GLM | the test on generic module names passes if the name was loaded at collection already | right: the names are removed first (vote D5) |
| GLM | the gaps are measured again without the XLA flags | does not hold: the `icon_gaps` fixture of `tests/atmosphere/conftest.py` sets them |
| GLM | negative widths would be accepted | does not hold: `validate_config` refuses them (`test_bad_setting_raises`) |
| GLM | gradient tests at random points would miss a band of 1 % | does not hold: the points are those where smooth and hard form differ |
| GLM | the implicit TKE solve ignores the level below, the explicit one reads it | as in ICON; added to "ICON defects" |
| GLM | at a new TKE of exactly 0 the smooth form gives 0.1 of the old one, ICON 0 | right, added to the table of switches |
| GLM | some planted changes share the test that finds them | no change: the test found each of them, planted one at a time |

Round 2 on commit 2840a65b72 (comparison 11944686, tests 11944687 `126 passed`, rule checks 11944689, planted changes 11944688): codex FIX, GLM FIX. No defect of the module or its smooth forms.

| from | finding | outcome |
|---|---|---|
| codex | the test of hard choices takes `w == 0` for static everywhere, but in `diffuse_vert_velocity` w is the wind | right: accepted in `_max` and `_min` only (vote D5) |
| codex | largest gaps are given as upper bounds, but are rounded | "about", and the texts say rounded |
| codex | the kink in neutral air belongs to the stability term and `kh_ic`; the viscosities sit on their floor there | right, both texts corrected |
| codex, GLM | "what is not in it is equal to 1e-12" | "at most" |
| GLM | the docstring says bitwise, one array differs in the sign of zero | right, added |
| GLM | the renaming of the two TMX helpers is not in RULES.md | does not hold: "The port (stage B)" and "Existing code touched" name both; their tests pass (job 11943967: `622 passed, 2 skipped`) |
| GLM | more function names for the test of hard choices | added: `argmax`, `argmin`, `nan_to_num`, `trunc` |

Round 3 on commit 7ac3a87995 (comparison 11944969, tests 11944971 `126 passed`, the same with numpy's AVX-512 loops off 11944975 `126 passed`, rule checks 11944974, planted changes 11944972): GLM SHIP, codex FIX for two wrong numbers in the texts;
no defect of the module, the tests or the smooth forms.

| from | finding | outcome |
|---|---|---|
| codex | `ddt_u` and `ddt_v` do not both change by 0.17: 0.107 and 0.172 | right, each number given |
| codex | the table of the whole step puts the 0.0029 of `kh_ie` under viscosities | right, separate entries |
| codex | "within 1.3e-12" is rounded; the gap job of the handoff ran on another commit than the others | "about"; jobs listed by commit |
| Claude | the rule check that fails is no longer red on main | corrected in the handoff |
| GLM | "Existing code touched" named one of the two renamed helpers only; round 3 and its jobs not recorded yet | both named; this table |

Round 4 covers these changes of the texts only. Its verdicts and the jobs of the final commit are in the pull request.

Planted changes for the tests of rounds 1 and 2, one at a time in a private copy (jobs 11944688, 11944972): a comparison that starts with `cfg.`, a call of `jnp.less`, a test of the vertical wind against 0, an absolute floor under either band and a plain `import compare_port` in the
gap script are each found by the test meant for it.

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

UNASKED decisions: none known. Q13 to Q25, B13 to B21 and C13 to C24 were built first and voted afterwards; the votes agreed with what was built, or it was changed.

## OPEN FOR COORDINATOR

1. Water on terrain: ICON's horizontal scalar diffusion does not conserve qv and qc over slopes (qv 1.2e-3 to 3.5e-3 of the sum of the absolute changes on the banked terrain cases, round-off on flat layers). Kept as in ICON,
   as answered; the user decides before any wiring.
2. "ICON defects" and P1 to P5 above are to be collected for the user. The Deardorff path cannot run in ICON at this commit (P1).
3. The slopes at cells and vertices (`init_vertical_grid_for_les`) do not exist in the repository. The port takes them as plain inputs, so nothing can drive the scheme on a model grid until somebody adds them.

## HANDOFF

Stages A to C are complete on branch `feat/icon2-les_sgs_3d_metric`; stage D is the review above and the pull request to main, whose text has the jobs and the two verdicts for the final commit. Next: stage E, the independent audit. The coordinator merges.

- Oracle rerun: `sbatch scripts/cluster/icon_physics/build_run_les_sgs_oracle.sbatch` from a clean tree with `WT` set (see its header). It must end with `ORACLE_JOB_DONE`.
  `FIRST_BANK=1` makes a new bank instead; it is needed after any edit of a harness file, because the manifest pins their hashes. RULES.md and `port/` are not pinned.
- Port: `icon_les_metric.py`; tests `tests/atmosphere/test_icon_les_metric_oracle.py` (hard form, mutants) and `test_icon_les_metric_smooth.py` (gaps, gradients, direct tests); `port/compare_port.py` (with the two XLA flags; `--case`,
  `--mutant`, `--as-shipped`), `port/smooth_gaps.py` (`--summary`, or a file name to write the table).
- The test measures the gap table again. Any change of a smooth form, a width or the bank needs a new table (`smooth_gaps.py OUT.json`, copied to `tests/atmosphere/icon_les_metric_smooth_gaps.json`) with the reason in the commit.
- Traps: under the comparison's XLA flags a scatter of ONE scalar crashes the compiler (`.at[:, k].set(0.0)` is fine); one process that compiles too many variants of the port runs out of memory for compiled code
  (`LLVM ERROR: Unable to allocate section memory`): `jax.clear_caches()` helps.
- Jobs of stage C: comparison 11943278, as shipped 11943279, gap table 11943280 (`RESULT table identical`), oracle test 11943281 (`25 passed`), collection of tests/atmosphere 11943284 (no errors), all on e900deebe9; after it only the
  sweep tool, the choice of points in one gradient test, one assertion in it and this file changed.
- Jobs of stage D. On 1742aa6460: gap table of every array 11944556. On 022fe6082e: tests of the TMX modules 11943967 (`622 passed, 2 skipped`). On 2840a65b72: planted changes 11944688, comparison 11944686, tests 11944687 (`126 passed`), rule checks 11944689
  (`1 failed, 15709 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, for two DCMIP files that this branch does not touch; red from the base of the branch, corrected on newer main by 02d0f971c6). No line of code of the module changed in stage D, only its docstring.
