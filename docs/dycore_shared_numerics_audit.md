# Dycore shared-numerics audit (2026-12-13)

Base: `main` @ `b2e6f27e79`. Scope: every atmosphere dycore (FV3 duo cube, lat-lon
C-grid PE, generic PE, MPAS PE + MPAS compressible Euler, cube compressible Euler,
spectral PE, spectral NH, SPEEDY, LES/CRM plane: spectral LES, pseudo-incompressible,
compressible plane), ICON-NH (branch `work/icon-nh`, read only) and the ocean
dycores where they share a filter family. Read-only inventory; consolidation PRs are
listed at the end.

Principle (user): **composability** -- a numerical option is a shared, grid-agnostic
module, opt-in, default OFF where new, one config name across dycores, every
dycore's default bit-identical.

Paths: `A/` = `packages/atmosphere/legoesm/atmosphere/dynamics/`,
`C/` = `packages/core/legoesm/core/`, `G/` = `packages/core/legoesm/grids/`,
`T/` = `packages/core/legoesm/timestepping/`.

Verdicts: **DUP** = same math written twice (consolidate); **DELIB** = differs on
purpose, reference-faithful (keep, reason cited); **GAP** = a dycore lacks the
family; **DEAD** = no production caller.

---

## 1. Summary table (family x dycore)

Y = has it, n = lacks it, (d) = only via the driver, - = not applicable.

| Family | FV3 duo | latlon PE | generic PE | MPAS PE | MPAS CE | cube CE | spectral PE | spectral NH | SPEEDY | spectral LES | pseudo-inc. | plane CE | ICON-NH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| del2 horiz. | Y d2_bg/dddmp | Y A_h | via lane | Y | Y | - | n | n | Y top lvl | n | n | n | Y (Smag) |
| del4/del6 | Y nord | Y nu_del4 | via lane | Y (+p_s) | Y | - | Y expl/impl | Y expl | Y del8 impl | Y k^4 opt | Y FD opt | Y | Y |
| divergence damping | Y nord/d4_bg | Y div4 | via lane | Y nu_div4 | **GAP** | - | n | n | Y thdd | Y opt | n | n | Y |
| polar Fourier filter | - | Y | latlon lane | - | - | - | - | - | - | - | - | - | - |
| spectral filter / dealias | - | - | - | - | - | - | Y exp + 2/3 | 2/3 only | - | Y sharp 2/3 | - | via spectral_plane | - |
| Shapiro | n | n | n | n | n | n | - | - | - | n | Y (only one) | n | n |
| time filter (leapfrog) | - | - | - | - | - | - | Y RAW | - | Y SPEEDY RAW | - | - | - | - |
| top Rayleigh sponge | **GAP** (tau>0 refused) | Y + (d) | latlon lane | (d) only | Y sin2 | Y kernel | Y sigma sin2 | Y sin2 | Y m=0 drag | **GAP** | **GAP** | Y sin2/SAM (w only; all 5 fields if `sponge_w_only=False`) | Y (ICON damp) |
| top del2 sponge | Y (on) | n | MPAS lane | Y (off) | n | - | Y CAM-SE 4/2/1 | n | Y | - | - | - | - |
| tridiagonal solve | inline (Fortran) | - | - | - | - | shared | - | shared | - | shared | BiCGSTAB | shared | inline `_thomas` |
| semi-implicit | FV3 riem | n | n | n | **GAP** (explicit only) | shared SI | shared HS | SI acoustic | SPEEDY SI | projection | Poisson | SI | ICON implicit w |
| moist buoyancy | **passive by default** (moist=False) | Y T_rho | Y | Y | Y theta_m | **dry kernel** | Y T_rho | Y theta_rho | Y T_rho | Y | Y theta_rho | SAM linear b only | Y |
| positivity stage | Y (apply_water_positivity) | Y | Y | Y | n | n | Y | n | by construction | script | script | script | (ICON agent) |
| mass fixer | FV3 | Y | Y | Y | Y | Y | Y (log anchor) | Y | **n** | - | - | Y anomaly | - |
| energy fixer | FV3 consv_te | Y | Y | Y | n | n | Y | n | n | - | - | n | - |

---

## 2. Horizontal filters and damping

### 2a. Spherical-harmonic (spectral) hyperdiffusion / filters
| Implementation | file:line | Math | Callers | Verdict |
|---|---|---|---|---|
| `spectral_hyperdiffusion` / `_3d` | `G/gaussian.py:1030`, `:1707` | `-nu [n(n+1)/a^2]^p c` explicit | spectral PE `:1105`, spectral NH `:508`, spectral SW `:246`, spectral tracers `:259` | **DUP** pair (2-D/3-D bodies identical) |
| `hyperdiff_coeff_for_efold` | `G/gaussian.py:1695` | `nu = 1/(tau eig_max^p)` | driver | canonical |
| spectral PE implicit HD | `A/gcm/spectral_pe.py:2065` | `exp(-nu eig^p dt_eff)`, div uses factor^2 | spectral PE | eigenvalue recomputed inline here and at `:2156` (tracer filter) -- **DUP** of the gaussian eigenvalue |
| `compute_spectral_filter` | `A/gcm/spectral_pe.py:1339` | `exp(ln(cutoff)(n/N)^order)` | spectral PE | **DUP** of `A/gcm/spectral_sw.py:338-350` (numpy rebuild) |
| `dealiasing_mask` | `G/gaussian.py:1061` | 2/3 truncation | PE/NH/SW | canonical |
| SPEEDY `hordif` | `A/gcm/speedy_pe.py:536` | `(n(n+1)/N(N+1))^npowhd/(thd 3600)`, backward implicit vs n-1 | SPEEDY | **DELIB** (SPEEDY `horizontal_diffusion.f90`, docstring `:38-54`) |

**Gap:** spectral NH has only explicit HD + 2/3 dealias; no implicit HD or exponential
filter option (both exist in spectral PE; an NH filter opt-in from PR #2882 was withdrawn
in #2888: it had no energy/momentum sink). Candidate: lift the spectral PE implicit
factor and `compute_spectral_filter` into `G/gaussian.py` and expose them on spectral NH
(opt-in).

### 2b. Planar FFT filters (LES)
| Implementation | file:line | Math | Verdict |
|---|---|---|---|
| `spectral_plane._apply_spectral_hyperdiff` | `A/les/spectral_plane.py:280` | implicit `1/(1+dt K k^4)` | canonical for the plane |
| `spectral_les_plane._horizontal_hyperdiff` | `A/les/spectral_les_plane.py:1256` | explicit `-nu4 k^4` | different time treatment (explicit tendency); same k^4 |
| spectral LES sharp cutoff | `A/les/spectral_les_plane.py:390-400,495` | radial 2/3 cutoff | **DELIB** (reason at `:90-106`) |
| `spectral_plane_ops.biharmonic_spec` / `laplacian_spec` | `C/spectral_plane_ops.py:215/208` | k^4 / -k^2 | **DEAD** (spectral_plane builds k^4 inline) |

### 2c. Finite-difference del2/del4, Shapiro
| Implementation | file:line | Verdict |
|---|---|---|
| plane CE inline `-c lap5(lap5 f)` | `A/les/compressible_euler_plane.py:2221-2270` (+ halo twin `compressible_euler_plane_halo.py:~715-745,1135`) | **DUP** of `pseudo_incompressible_plane._hyperdiff` (`:368`); halo twin differs only by an exchange between passes |
| `operators_latlon.hyperdiffusion` / `_3d` | `C/operators_latlon.py:189`, `C/operators_latlon_3d.py:150` | canonical lat-lon |
| cube scalar biharmonic | `C/operators_cdgrid.py`: compact Laplacian applied twice; separate 3D operators in `C/operators_3d.py` | 2D collocated helper retired in #3031 |
| latlon PE del4 + CFL row cap | `A/gcm/primitive_eq_latlon_cgrid.py:826`; `A/gcm/shallow_water_latlon_cgrid.py:667` | canonical (shared by latlon SW/PE/generic) |
| MPAS PE `mpas_momentum_dissipation` | `A/gcm/primitive_eq_mpas.py:616` | canonical MPAS |
| MPAS CE del2/del4 inline | `A/gcm/compressible_euler_mpas.py:232-250` | **DUP** of `mpas_momentum_dissipation` (minus sponge / edge scaling) |
| p_s del4 | `A/gcm/primitive_eq_mpas.py:1162-1166` vs `A/gcm/primitive_eq_generic.py:893-899` | **DUP** only while the per-edge del4 scale is unit: the generic lane multiplies the outer gradient by `s4` (from `edge_damping_scales`, `A/gcm/primitive_eq_mpas.py:561`; built at `A/gcm/primitive_eq_generic.py:858-863`), which is the identity with `edge_scaled_damping=False` (and also with `damping_exp_del4=0`); with a non-unit scale the two differ |
| cdgrid del4 | `C/operators_cdgrid.py:1365-1377` | research lane |
| `_shapiro_h` | `A/les/pseudo_incompressible_plane.py:374` | only Shapiro in the atmosphere -- **GAP** elsewhere (low value: no reference scheme of the other dycores uses one) |

### 2d. Divergence damping
| Implementation | file:line | Verdict |
|---|---|---|
| `div_damp_del4_3d` (CAM ldiv4) | `C/operators_voronoi.py:869`; coeff `0.01 A_cell^2/DT` global (`coupler/.../component_factory.py:227`) | MPAS PE |
| latlon PE div4 | `A/gcm/primitive_eq_latlon_cgrid.py:850`; per-row `0.01 area_row^2/dt` | same operator, different coefficient convention -- **DELIB** (rationale `:266-276`); a shared coefficient helper is possible |
| FV3 nord / d4_bg / dddmp | `C/fv3_duo_sw_core.py:2729`, `:2934` (JAX); `C/fv3_native_duo_sw_core.py:1051`; `C/fv3_native_d_sw.py:3540` (NumPy oracle) | **DELIB** two-lane (oracle + certified twin, `fv3_duo_sw_core.py:1-10`) |
| cdgrid FV3-Smag div damping | `C/operators_cdgrid.py:1389-1399` (`cdgrid_momentum_tendencies`) and `:1618-1632` (`fv3_sw_tendencies`) | NOT a DUP: different math. The first interpolates `abs(div)` to corners before the `min(0.20, dddmp abs(div))` clip and adds the corner gradient to the D-grid tendencies; the second clips at cell centres and interpolates the corner gradient back to centres (and threads `fortran_dir_aware_corners`). Distinct operators |
| `default_div_damp_coeffs` | `C/operators_fv_cubed.py:13` | **DEAD** |
| spectral LES `_divergence_damping` | `A/les/spectral_les_plane.py:1273` | opt-in, documented "largely redundant" |

**Gap:** MPAS compressible Euler has no divergence damping (MPAS-A itself has
`config_smdiv` 3-D divergence damping on the acoustic step). Candidate opt-in reusing
`div_damp_del4_3d`.

### 2e. FV3 vorticity del-n (`del6_vt_flux`) -- 5 copies
`C/fv3_duo_sw_core.py:912` (JAX production), `C/fv3_native_d_sw.py:1707` (NumPy oracle),
`C/fv3_nh_core.py:1063` (documented as a different operator, `:19-25`),
`C/fv3_del6_vt_flux.py:84/233` (research), `C/fv3_sw_core.py:2018` (experimental).
**DELIB** for the oracle pair; the research/experimental copies are candidates for
retirement, not for merging into the oracle lane.

### 2f. Smagorinsky / Leith horizontal
`C/operators_voronoi.py:962/1028/1150` (MPAS, ocean); ocean latlon twin
`ocean/dynamics/latlon_cgrid_operators.py:3353`; `C/_smagorinsky_visc.py:62/159` (cube,
docstring "NOT YET wired": **DEAD**). LES SGS closures are turbulence, not filters.

### 2g. Polar Fourier filter
Single implementation `G/polar_filter.py:65/211/242`, shared by latlon PE/SW, sharded
step, latlon MPI and the ocean. Nothing to do.

---

## 3. Time filters
| Implementation | file:line | Form | Verdict |
|---|---|---|---|
| `robert_asselin_filter` | `T/semi_implicit.py:675` | RAW, simultaneous: `d = (g/2)(x- - 2x + x+)`, `x += a d`, `x+ -= (1-a) d` | canonical; spectral PE `:2797` |
| `speedy_raw_filter` | `A/gcm/speedy_pe.py:746` | SEQUENTIAL: n+1 correction reads the filtered n; coefficient `rob` (not `rob/2`) | **DELIB** (speedy.f90 `step_field_2d`, vote 2026-12-01, docs/speedy_dycore.md) -- variant belongs next to the canonical RAW in `T/semi_implicit.py` |
| ocean `_asselin` | `ocean/dynamics/ocean_model_latlon_cgrid.py:17764`, `:18132` (two identical closures) | plain RA `n + g(b - 2n + a)` (NEMO `dynatf_qco`) | **DUP** pair inside one file; equal to the canonical RAW at `gamma=2g, alpha=1` |
| ocean `_thickness_weighted_asselin` | `ocean/dynamics/ocean_model_latlon_cgrid.py:3486` | NEMO `tra_atf_qco_lf` content filter | **DELIB** |

Only leapfrog dycores need a time filter (spectral PE, SPEEDY, NEMO ocean); RK dycores
have no gap.

---

## 4. Sponge / Rayleigh / top absorbers
| # | Implementation | file:line | Formula | Callers | Verdict |
|---|---|---|---|---|---|
| S1 | `compressible_euler.sponge_profile` | `A/gcm/compressible_euler.py:608` | height frac, `c sin^2(pi/2 f)` or SAM `c zzz/(1+zzz)` | spectral NH, MPAS CE, plane CE (+halo), latlon PE (on `-Hs ln sigma`), LES nudging, `_future` | canonical height sponge |
| S2 | `spectral_pe.compute_sponge_factor` | `A/gcm/spectral_pe.py:1366` | sigma frac `(st-s)/st`, `sin^2/tau`, `exp(-rate dt)` | spectral PE, ML/AIMIP scripts | **DUP** taper |
| S3 | driver latlon `fric_decay` sponge | `coupler/legoesm/driver/model_driver.py:6800-6809` | same sigma sin^2 taper, `* coeff/86400` | latlon driver | **DUP** of S2 taper |
| S4 | driver MPAS `sponge_decay` | `model_driver.py:14506-14515` | identical to S3, re-inlined | MPAS PE (its only top Rayleigh) | **DUP** of S3 |
| S5 | `primitive_eq_mpas.sponge_del2_profile` | `A/gcm/primitive_eq_mpas.py:560` | `factor^((n-k)/n)` multiplier on `nu_del2` | MPAS PE, generic MPAS lane | same shape as S6, multiplicative convention |
| S6 | `fv3_duo_stepper.sponge_d2_profile` | `C/fv3_duo_stepper.py:288` | `d2_top factor^(-k/n)` additive on `d2_bg` | FV3 duo | same shape as S5, additive convention (both kept) |
| S7 | spectral PE CAM-SE del2 top | `A/gcm/spectral_pe.py:2040-2058` | `nu_top (4,2,1)` | spectral PE | **DELIB** (CAM-SE) |
| S8 | SPEEDY strat diffusion + m=0 drag | `A/gcm/speedy_pe.py:529` | SPEEDY | SPEEDY | **DELIB** |
| S9 | `fv3_rayleigh_fast.compute_rff_profile` | `C/fv3_rayleigh_fast.py:33` | FV3 `Ray_fast` (module docstring), log-p sin^2 | tests only | **DEAD** (duo lanes refuse `tau>0`) |
| S10 | `fv3_sponge_boost.*` | `C/fv3_sponge_boost.py:18/83` | FV3 `d2_bg_k1/k2` | none | **DEAD** ("not ported") |
| S11 | physics `rayleigh_gwd` | `atmosphere/physics/gravity_wave_drag/rayleigh.py:123` | Isca | physics | physics, not dycore |

Observations: spectral NH and MPAS CE configs have no `sponge_profile_shape`
(SAM-rational taper unreachable there; the opt-in added by PR #2879 was withdrawn
in #2888 because nothing selected it); neither damps rho' while plane CE does. Config
names differ: plane/cube `sponge_profile_shape` vs latlon `sponge_shape`.
**Gaps:** no top Rayleigh sponge in spectral LES or pseudo-incompressible plane; FV3
duo refuses Rayleigh_Super (has the del2 sponge instead); MPAS PE only through the
driver.

---

## 5. Vertical numerics

### 5a. Vertical remap
FV3 `C/fv3_mapz.py` (JAX, canonical) + `C/fv3_native_mapz.py` (NumPy oracle) -- **DELIB**
twin. `G/vertical.py:1068/1284` are wrappers of `fv3_mapz.map1_q2` (used by latlon,
MPAS, spectral tracer remap). CAM `ppm2m` (`G/vertical.py:3550`) is Eulerian advection,
not remap (**DELIB**). `C/_future/vertical_remap.py` is **DEAD** (tests only; uniform-grid
edge formula ignores dp; limiter is a copy of `C/operators_fv.py:239 ppm_limit`).

### 5b. Tridiagonal solvers
No inline Thomas solver in `A/{gcm,les,crm,shared}`: all implicit vertical solves call
`T/tridiagonal.py`. Inline sweeps exist only in the FV3 core (`C/fv3_nh_core.py:205-290`
`sim1_solver`, `:597` `edge_profile`; `C/fv3_mapz.py:332,385`) and copy the Fortran
normalisation (**DELIB**; the w sweep is not bit-expressible via `thomas_solve`), and
in ICON-NH (`icon_nh.py:417 _thomas`, branch, owned by the ICON agent).
`T/banded.py:30` has no dycore caller.

### 5c. Semi-implicit / acoustic
| Item | file:line | Verdict |
|---|---|---|
| Hoskins-Simmons SI | `T/semi_implicit.py:296/380` | canonical (spectral PE; hybrid refused `spectral_pe.py:1443`) |
| SPEEDY implicit | `A/gcm/speedy_pe.py:348/360` | **DELIB** (`implicit.f90`) |
| `precompute_si_tridiag_bands` | `A/gcm/compressible_euler.py:928` | canonical |
| fallback band assembly in `semi_implicit_acoustic_column_kernel` | `A/gcm/compressible_euler.py:~1103-1138` | **DUP** (verbatim) of the above |
| `acoustic_substeps_semi_implicit` body | `A/gcm/compressible_euler.py:1297-1372` | **DUP** of the SI kernel (callers: `_future`, tests, bench) |
| MPAS CE explicit acoustic | `A/gcm/compressible_euler_mpas.py:530-637` | divergent **DUP** of `acoustic_column_kernel` (no beta, dtheta/dz=0 BC, moist theta_m) |
| spectral NH explicit / SI acoustic | `A/gcm/spectral_nh.py:586-678/680-770` | divergent **DUP** (no beta; BC deliberate per `:694`) |
Recommendation: one forward-backward column kernel parameterised by moist form
(none / theta_m / theta_rho), beta and theta BC. High value, high risk (bit identity of
three dycores' acoustic loops) -- deferred to its own PR series.

### 5d. Hydrostatic integration / geopotential
`G/vertical.py:486 compute_geopotential` and `:2975 compute_geopotential_hybrid` share an
identical integration body (**DUP**, factor into one helper bit-identically; routing
sigma through the hybrid path is NOT bit-identical). AS83 (`:2798`), SPEEDY
(`speedy_pe.py:270`), FV3 `geopk` (`C/fv3_pgrad.py:879`) **DELIB**.
`C/fv3_dynamics.py:162-169` duplicates the geopk down-scan (Fortran has it twice too).
`packages/atmosphere/legoesm/atmosphere/_future/_fv3_lin_pgf.py:98` **DEAD**. Spectral-LES moist reference
(`A/les/spectral_les_moist.py:142-175`) uses midpoint quadrature (docstring says
trapezoidal -- doc bug).

### 5e. Pressure-gradient forms
Generic PE (`A/gcm/primitive_eq_generic.py:285-301`) is canonical; latlon/MPAS legacy
copies are kept for A/B (MPAS hybrid PGF is the known #1029 defect). Spectral PE,
SPEEDY, NH Exner PGF, FV3 Lin-1997 contour PGF, anelastic projections: **DELIB** per
reference.

### 5f. Virtual / density temperature, moist EOS
| Implementation | file:line | Verdict |
|---|---|---|
| `thermo.virtual_temperature` / `density_temperature` | `packages/core/legoesm/thermo.py:990/1016` | canonical |
| `physics/_shared.virtual_temperature` | `atmosphere/physics/_shared.py:254` | **DUP**, bit-identical |
| `primitive_eq_generic.moist_density_temperature` | `A/gcm/primitive_eq_generic.py:198` | wrapper of thermo (OK) |
| `speedy_density_temperature_increment` | `A/gcm/speedy_pe.py:382` | wrapper; ignores `condensate_species` (always default tuple) |
| `compressible_euler.moist_theta_factors` | `A/gcm/compressible_euler.py:510` | built on thermo (OK) |
| `pseudo_incompressible_plane._theta_rho` | `A/les/pseudo_incompressible_plane.py:234-250` | **DUP**, bit-identical to `moist_theta_factors(density="dry")[1]` |
| `spectral_les_plane.virtual_theta` | `A/les/spectral_les_plane.py:1136` | algebraic DUP of `density_temperature`; not bit-identical with >=2 condensate slots |
| plane SGS theta_v / SAM buoyancy | `A/les/compressible_euler_plane.py:952,1770` | SAM linearised buoyancy **DELIB** (`buoyancy.f90`) |
| FV3 zvir | `C/fv3_dynamics.py:318`; `A/gcm/fv3_duo_dynamics.py:641` | **DELIB** (GFS constants); vapour only, `moist=False` default = passive moisture |
| diagnostics copies | `A/crm/rce_diagnostics.py:428`; `A/les/column_les_diagnosis.py:349,507`; `A/les/spectral_les_moist.py:157` | bit-identical inline copies |

**Moisture-buoyancy gaps (Rule: moisture enters buoyancy):** FV3 duo passive by default,
no condensate loading even with `moist=True`; shared NH kernels dry (callers add
moisture); plane CE EOS/PGF dry, moisture only via SAM linear `b_moist` (DELIB).

---

## 6. Transport, limiters, positivity
- Limiter shape functions single-sourced in `C/flux_limiters.py` (van Leer, superbee,
  4-point face values); no local minmod/MC/superbee anywhere. WENO single-sourced in
  `C/weno.py`.
- **DUP:** `A/gcm/compressible_euler.py:648 _theta_vert_advection_van_leer_kernel` vs
  `A/les/compressible_euler_plane.py:1698 vertical_advection_van_leer_plane` (same body;
  plane has an nlev<=2 fallback).
- **DUP:** inline CW84 PPM limiter in `C/operators_cdgrid.py:150-170` vs
  `C/operators_fv.py:239 ppm_limit` (algebra checked: `q6 dq == a6da`).
- Metric sigma van Leer `G/vertical.py:714/739/3293` **DELIB** (non-uniform spacing).
- FV3 PPM oracle/twin (`C/fv3_native_d_sw.py`, `C/fv3_tp_core.py`) **DELIB**.
- Zalesak FCT on three grids (`A/gcm/tracer_transport_mpas.py:445`, `C/operators_cdgrid.py:835`,
  `ocean/advection.py:853`): grid-specific ports; a shared R+/R- kernel possible, low value.
- **Excluded (ICON agent):** positive-definite tracer flux limiter
  (`A/gcm/gaussian_fv_transport.py:225 _limited_tendency`; generic module on `work/icon-nh`).
- Positivity: `C/conservation.py:379/484/252` canonical, used by every GCM.
  **DUP:** `A/les/spectral_les_moist.py:93 conserving_positive` (same per-column borrow,
  non-trailing axis, always-zero degenerate column) and
  `A/shared/tracer_positivity.py:41 clip_positive_compensated` (global reduction).
  FV3 `fillz` (`C/fv3_mapz.py:1127`, `C/fv3_native_mapz.py:740`) **DELIB** (fv_fill.F90).
  Dead import `conservative_positive_clip*` in `A/gcm/primitive_eq_mpas.py:34-35`.

## 7. Held-Suarez / DCMIP
- `atmosphere/forcing/idealized/held_suarez.py`: single T_eq/k_T core (`:78/128/133`);
  four per-grid wrappers repeat the p_full/sigma_eff block (`:207,365,530,714`) and three
  init functions repeat the same IC (`:247,404,589`) -- **DUP** boilerplate (grid
  differences: MPAS edge sigma, spectral vor/div analysis).
- FV3 `hswf` (`C/fv3_native_physics_coupling.py:119/462/578/950`): implicit relaxation,
  pkz-based T_eq, strat option, small-planet scaling -- **DELIB** (oracle parity; factory
  refuses the shared HS on the duo lane).
- DCMIP-2016 baroclinic wave: FV3 oracle `C/fv3_native_dcmip16_bc.py` **DELIB**; JAX
  `G/cubed_sphere.py:2474-2645` test-only (**DEAD** in production); all-grid IC lives in
  `packages/atmosphere/legoesm/atmosphere/idealized/baroclinic_wave.py`. DCMIP-2025 single-sourced.

## 8. Mass / energy diagnostics and fixers
- Dry-mass: `C/conservation.py` `fix_mass_hydrostatic(_target)`/`fix_ps_mass(_target)`
  family (four variants of one formula); `A/gcm/primitive_eq_mpas.py:1800
  _fix_mass_mpas_hydro` duplicates `fix_ps_dry_mass_target` and disagrees with
  `parallel/voronoi_mpi.py:688` on accumulator precision.
- NH: cube/MPAS `fix_mass_nonhydrostatic(_mpas)` DUP pair; plane anomaly form **DELIB**.
- Spectral `global_dry_mass` (`spectral_pe.py:1751`) returns TOTAL mass -- misleading name.
- Water: `fix_total_water` **DEAD**. `fix_moisture_hydrostatic` is LIVE (not dead): the
  driver calls it when the moisture fixer is on, in the per-step moisture update
  (`coupler/legoesm/driver/model_driver.py:3068`, when `target_moisture` is set) and in
  the compiled split-step finalizer (`coupler/legoesm/driver/compiled_segments.py:2023`,
  when `statics.fix_moisture`). Not a deletion candidate. CRM `fix_moist_mass_plane`
  same factor.
- Energy: `dycore_column_energy`/`energy_fixer_dT` canonical; `speedy_total_energy` same
  formula with SPEEDY constants; `tools/diagnostics/total_energy_{pe,nh}.py` **DEAD**
  (NH one omits the terrain Jacobian).
- **Gaps:** no energy fixer in SPEEDY, spectral NH, cube/MPAS CE, plane; no mass fixer in
  SPEEDY.
- **Excluded:** conservation-test fixes (branch `fix/conservation-sweep-2026-12`) and the
  dycore acceptance gate (PR #2750, `work/dycore-gate`) -- not touched.

## 9. Halos and poles
Cube research halos (`G/halo.py`, `G/duogrid.py`) vs FV3 oracle halos
(`G/fv3_native_halos.py`, `G/fv3_duo_halos.py`): **DELIB** separate lanes. Lat-lon pole
fold `G/halo_latlon.py:140 fold_pole_rows` re-implemented in
`parallel/latlon_spmd.py:484` and `A/gcm/gaussian_fv_transport.py:184` (**DUP**).
`A/gcm/shallow_water_generic.py:165` duplicates `_zero_v_at_pole`. Polar caps only in
latlon SW (PE uses a wall/vertex-PV design).

---

## 10. Recommendations and status

| # | Item | Action | Status |
|---|---|---|---|
| 1 | Sponge profiles S1-S6 | new `legoesm.core.sponge`; migrate S1-S6 bit-identically; add `sponge_profile_shape` to spectral NH + MPAS CE (default sin2) | PR #2879 (`refactor/shared-sponge`); the NH / MPAS CE shape opt-in withdrawn in #2888 (no config selected it) |
| 2 | LES top sponge gap | open: the opt-in from PR #2897 was withdrawn in #2900 (its sin2 / sam_rational profiles are not SAM 6.11's geometric `tau = 60 s (1800/60)^((z_top-z)/(z_top-z_base))` over the top 30 %, it removed KE with no recorded sink, and nothing selected it); the spectral LES driver keeps its own inline sponge | FV3 duo `Rayleigh_Super` deferred (pressure-profile Fortran port, oracle-checked) |
| 3 | Time filters | new `legoesm.timestepping.time_filters`: plain Asselin (ocean), RAW simultaneous (spectral PE), SPEEDY sequential RAW, three explicit forms | PR #2881 (`refactor/shared-time-filters`) |
| 4 | Spectral filters | `grids.gaussian.exponential_spectral_filter`; spectral PE + SW migrate; spectral NH opt-in `spectral_filter_{order,strength}` (default off) | PR #2882 (merged); NH opt-in withdrawn in #2888 (nothing selected it; removed KE and angular momentum with no sink); SH hyperdiffusion 2-D/3-D damping pair -> PR #2892; spectral-PE implicit factors kept inline (weak-typed integer eigenvalue sets the tracer-filter dtype) |
| 5 | Virtual temperature dups | `_shared.virtual_temperature`, `_theta_rho`, diagnostics copies -> thermo | PR #2895 (`refactor/virtual-t-to-thermo`); `spectral_les_plane.virtual_theta` kept (not bit-identical) |
| 6 | Geopotential body | one integration helper for sigma + hybrid | PR #2891 (`refactor/geopotential-sb81-helper`) |
| 7 | MPAS CE del2/del4 + p_s del4 | call `mpas_momentum_dissipation` (del2/del4 only) | PR #2896 (`feat/mpas-ce-shared-dissipation`); its CE opt-in `nu_div4` + top del2 sponge withdrawn in #2900 (no config selected them; KE sink unrecorded); p_s del4 kept (legacy MPAS A/B lane vs generic `gops`: the same operator while the per-edge del4 scale is unit, different when it is not; section 2c) |
| 8 | FD biharmonic (plane, pseudo-inc.) | one plane horizontal Laplacian (`plane_operators.horizontal_laplacian`) | PR #2894 (`refactor/plane-horizontal-laplacian`) |
| 9 | Acoustic column kernel (6 copies) | one parameterised kernel | deferred: design note in section 11 |
| 10 | Positivity dups (`conserving_positive`, `clip_positive_compensated`) | -> `conservative_positive_clip` | not done: NOT bit-identical (degenerate-column rule, `eps_eff` floor, trailing-axis only, global vs per-column borrow) -> would change default conservation behaviour |
| 11 | HS wrappers / init dedup | one p-sigma helper | PR #2893 (`refactor/held-suarez-pressure-helper`); init functions kept (grid-specific) |
| 12 | Dead code (S9, S10, `_smagorinsky_visc`, `default_div_damp_coeffs`, `biharmonic_spec`, `_future/vertical_remap`, `_fv3_lin_pgf`, `cubed_sphere.dcmip16_*`, `fix_total_water`, `tools/diagnostics/total_energy_*`) | delete or `_future/` | not done (deletion is the user's call) |
| 13 | Positive-definite limiter, acceptance gate, conservation tests | owned by other agents | excluded |
| 14 | FV3 oracle/twin lanes, fillz, SPEEDY, CAM-SE, SAM buoyancy, AS83, metric van Leer | keep | DELIB |

## 11. Phase 2 (2026-12) -- moisture-in-buoyancy, positivity, deferred items

**Moisture in buoyancy.**
- Shared CE acoustic kernels: optional `theta_rho_fn` (total-density form) -- PR #2889.
  The lat-lon C-grid CE passes it via `moist_density_temperature`, but that lane does
  not transport tracers, so since #2900 its step refuses any state carrying water
  (moist or passive) until conservative tracer transport is added; only its slow
  tendencies evaluate the moist form. (The cube C-D CE was removed; the plane CE keeps
  SAM buoyancy, DELIB.)
- FV3 duo (report only, defaults unchanged): `FV3DuoConfig.moist=False` is the dry-deck
  default; the driver sets `moist=True` whenever moist physics runs
  (`component_factory.py`), so virtual T (`zvir`, Fortran `moist_phys`) is already on in
  every moist run. Condensate loading (`USE_COND`/`MOIST_CAPPA`) is PR #2758, pending its
  oracle certification. Still missing beyond #2758: driver wiring of `use_cond`/`cond_nwat`
  after certification; an NH moist production lane; a restart flag for `use_cond`/cappa;
  `(1-q_con)` in the Kessler T diagnosis, `nh_p_grad` and `fast_sat_adj`.

**Positive-definite limiter.** `core.positive_definite` dtype guards (fp16 NaN, fp64
without x64) -- PR #2890. ICON's horizontal limiter is NOT unified with it: it uses
`smooth_min_c1(ratio, 1, limiter_width)` and `_WP_EPS` with a c2e outflow sum, vs the
core's exact `min`, `DBL_EPS` and `segment_sum` order (not bit-identical).

**Acoustic column kernel (item 9) -- design note, not implemented.**
Six forward-backward column loops: `acoustic_column_kernel`,
`semi_implicit_acoustic_column_kernel`, the inlined body of
`acoustic_substeps_semi_implicit` (all `compressible_euler.py`), the MPAS CE explicit
loop (`compressible_euler_mpas.py`), and spectral NH explicit / SI (`spectral_nh.py`).
They differ along four axes, each of which must become an explicit, static argument
(never averaged):
1. *moist form*: none / `theta_rho` total density (CE kernels, PR #2889) / MPAS `theta_m`
   with `theta_m/(1+q_t)` PGF (`moist_theta_factors(density=...)` already names both);
2. *off-centering* `beta` (CE kernels only; MPAS / spectral NH have none);
3. *theta boundary rule* (CE: kernel default; MPAS: `dtheta/dz = 0`; spectral NH: its
   own BC, deliberate per `spectral_nh.py:~694`);
4. *implicit operator*: explicit, SI with precomputed `precompute_si_tridiag_bands`, SI
   with in-kernel fallback band assembly (the verbatim DUP of the precompute), and SI
   with `implicit_buoyancy`.
Plan, one PR per step, each with a main-vs-branch raw-bit probe of every caller:
(a) make the SI fallback band assembly call `precompute_si_tridiag_bands`; (b) make
`acoustic_substeps_semi_implicit` scan `semi_implicit_acoustic_column_kernel` instead
of its inlined copy (watch XLA fusion: a scan body change can move bits; probe under
jit); (c) express the MPAS CE loop as the CE kernel with `beta=0`, `theta_m` moist form
and its BC flag; (d) spectral NH last (spectral-space caller, deliberate BC). Steps
(c)-(d) are only worth landing if (a)-(b) show the parameterised kernel stays
bit-identical; otherwise keep them DELIB with the axis table above as documentation.

**Dead code (item 12)** is left for the user.

