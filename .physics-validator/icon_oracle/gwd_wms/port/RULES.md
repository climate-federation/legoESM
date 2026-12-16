# ICON 2026.10 non-orographic GWD (mo_gwd_wms) -> ifs_wms.py: ForTress rules

Oracle: ICON 7de853356c `src/atm_phy_schemes/mo_gwd_wms.f90` (gwdrag_wms),
`data_gwd.f90` (sugwwms), and the call + post-processing of
`atm_phy_nwp/mo_nwp_gw_interface.f90:234-275`, compiled with gfortran 8.5
`-O0 -ffp-contract=off` (no `-fdefault-real-8`: every real literal in the two
modules is kind-suffixed), called through `oracle_wrapper.f90` (BIND(C)) on
fresh copies; INTENT(IN) arrays checked unchanged.  Shims: `mo_cuparameters`
(lhook off), `mo_nwp_tuning_config` (tune_gfluxlaun 2.5e-3, tune_gcstar 1, set
per call by the wrapper), `mo_atm_phy_nwp_config` (icpl_gwd_prec 0).

Port: the repo's OpenIFS 49r1 WMS port `gravity_wave_drag/ifs_wms.py` (vote G1:
extend, no new module).  The ICON routine is the 49r1 one with the differences
below (code diff of the two sources, comments and kinds stripped); everything
else, including the operation order, is identical, so `wms_drag` serves both.

## Rules (Fortran pattern -> guard -> JAX emission)

| id | ICON construct | guard | emission |
|---|---|---|---|
| G-R1 | `incdim = 20`, `zcimin = 0.25` | static PARAMETER / local constant | `IFSWMSConfig.n_phase_speeds`, `c_min_m_s` -> `_spectrum(n, c_min)` (CPython libm exp, glibc as gfortran) and the critical-speed seed |
| G-R2 | `zfluxlaun = gfluxlaun` (lozpr = F) | icpl_gwd_prec = 0 (ICON default) | `launch_flux_mode = "constant"`: launch flux broadcast, no grid-size factor, no Gaussian |
| G-R3 | `IF (lozpr)` ngauss 1 / 2 / 4 | icpl_gwd_prec > 0 only | NOT PORTED (vote G4); no field selects it |
| G-R4 | `sugwwms` klaunch from `ppref` (> 45000 Pa rule) | same rule as SUGWWMS 49r1 | `wms_launch_level` on the lane's standard pressures (vote G8) |
| G-R5 | `0.125_vp*ddt_u_gwd(:,1)` | static | `top_layer_factor` multiply, before the cap (ICON order) |
| G-R6 | `SIGN(MIN(0.05_vp,ABS(x)),x)` | traced state | `smooth_clamp(x, -cap, cap, 1/(w*cap))`, `w = tendency_cap_rel_width` (0.01, vote G5); w = 0 -> `clip`, bitwise (incl. -0.0) |
| G-R7 | `ptstep = tcall_gwd` | dt_gwd rounded up to a multiple of dt when `MOD > 10 dbl_eps` (mo_atm_phy_nwp_config isModulo / roundToNextMultiple) | `wms_call_interval(dt, call_interval_s)`; lane kernel recomputes on that interval (vote G7) |
| G-R8 | `rd`, `cpd`, `grav` from mo_physical_constants (287.04, 1004.64, 9.80665) | oracle comparison only | passed as `R_d`, `c_pd`, `g` from the oracle's own values; the lane passes the repo's constants (as for ifs_wms) |

The four 49r1 RULE 5 switches (N^2 floor, critical speed, critical level,
saturation, deposition cap; vote V7 of the IFS port) are shared unchanged.

## Not ported / KNOWN DIFFERENCES

1. Frictional heating: ICON NWP applies none; `icon_wms` keeps the repo's
   energy-exact WMS heating (vote G6, B: energy closure over fidelity).
   ICON's dT = 0; the port's dT = -(u du + v dv + dt/2 (du^2 + dv^2))/c_pd.
2. Launch level from standard pressures, not ICON's height-based pref (G8): the
   index can differ by one where the two references straddle 450 hPa.
3. lozpr branches (precipitation / Gaussian launch flux) not ported (G4).
4. SPPT perturbation of the tendencies (itype_stoch_phys 2-4) not ported.
5. RULE 5 smoothing at the default widths: gaps per fixture column in
   `tests/atmosphere/icon_wms_smooth_gaps.json` (evidence below).

## Votes (author / GLM / codex -> majority)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | extend ifs_wms.py vs new module | A | A | A | A (extend) |
| G2 | IFSWMSConfig fields (defaults = IFS) + `icon_wms_config()` preset | A | A | A | A |
| G3 | scheme name `icon_wms` in dispatch / validate_strict / run_amip; arm deck `amip_production_icon_wms.yaml` (+ test) | A | A | A | A |
| G4 | lozpr not ported, recorded | A | A | A | A |
| G5 | smooth tendency cap, `tendency_cap_rel_width` 0.01, hard at 0 | A | A | A | A |
| G6 | keep the IFS energy-exact heating for icon_wms (departure) | B | B | B | B |
| G7 | recompute every `call_interval_s` (ICON dt_gwd 1200 s), passed as ptstep | A | A | A | A |
| G8 | launch level from the lane's standard pressures | A | A | A | A |
| G9 | compiled ICON oracle, hard form bitwise in x64; IFS outputs preserved | A | A | A | A |

G3 detail: the arm deck composes `mcfarlane+icon_wms`, as `amip_ifs49r1.yaml`
composes `mcfarlane+ifs_wms` (production's orographic member kept).

## Evidence

(pending: build_run_gwd_oracle.sbatch)
