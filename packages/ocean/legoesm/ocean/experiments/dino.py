"""DINO (DIabatic Neverworld Ocean) — replication of Kamm et al. (2025).

Reference
---------
Kamm, D., Deshayes, J., & Madec, G. (2025). DINO: a diabatic model of
pole-to-pole ocean dynamics to assess subgrid parameterizations across
horizontal scales. *Geosci. Model Dev.*, 18, 8091-8107.
https://doi.org/10.5194/gmd-18-8091-2025

NEMO reference implementation: https://github.com/vopikamm/DINO/tree/v0.2.0
Zenodo deposit: https://doi.org/10.5281/zenodo.15016824

Scope
-----
Replicates the DINO 1° (R1) configuration on lat-lon (Mercator) and
MPAS regional grids. The domain is a 50°-wide Atlantic-sector basin
spanning ~70°S to 70°N with a re-entrant channel between 45° and 65°S.

Phase 2A — DINOConfig dataclass.

Other phases live in this module: bathymetry (Phase 2B), surface
forcing (Phase 2C), initial conditions (Phase 2D), vertical grid
(Phase 2E), and dispatch wiring (Phase 2F).

See ``docs/ocean/experiments/dino_replication_plan.md`` for the full
plan, decisions log, and audit findings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache as _lru_cache

import jax.numpy as jnp
import numpy as np

from legoesm.core.field import Field
from legoesm.core.smooth import smoothstep_quintic
from legoesm import constants
from legoesm.core.ocean_constants import (
    NEMO_CONSTANTS_CONFIG as _NEMO_CONSTANTS,
)
from legoesm.ocean.physics.shortwave_penetration import (
    ShortwavePenetrationConfig,
    shortwave_penetration_tendency,
)
from legoesm.ocean.vertical import (
    OceanZStarCoordinate,
    create_levy_stretched_z_star,
)
from legoesm.ocean.tracer_remainder import seeded


@dataclass
class DINOConfig:
    """Configuration for the DINO experiment (1° R1).

    All numeric defaults reflect the paper (Tables 1-2, Appendices A-D)
    and were cross-checked against the upstream NEMO namelist
    (vopikamm/DINO@v0.2.0, EXPREF/namelist_cfg, fetched 2026-05-14).
    See ``docs/ocean/experiments/dino_replication_plan.md`` for the
    decisions log.
    """

    # ------------------------------------------------------------------
    # Domain (Sect 2.2, Table 2)
    # ------------------------------------------------------------------
    lon_west_deg: float = -50.0    # western basin boundary
    lon_east_deg: float = 0.0      # eastern basin boundary
    lat_max_deg: float = 70.0      # symmetric N/S truncation latitude
    #   NB on the nemo_faithful_grid path the row count is fixed (n_lat=199 by
    #   NEMO's merc_proj), so the Mercator projection puts the outermost
    #   T-centre at ±69.852° — this 70° gates the valid range, not the exact
    #   edge, and it is NOT read on that path.
    # Opt-in: build the standalone lat-lon grid on NEMO's EXACT DINO R1 mesh
    # -- 52 zonal cells (T-centres lon [-0.5,50.5], U-faces [0,51]) x 199
    # meridional rows with the equator ON a T-point, outermost T-centre
    # ±69.852°, bit-exact against NEMO's own mesh_mask -- instead of the
    # legoESM [-50,0]/198×50 default. Default OFF so existing DINO runs are
    # byte-identical (the 50°-basin analytic bowl is not comparable). When ON,
    # the lon frame, sill anchor and vertical coordinate MUST be NEMO's — use
    # ``nemo_faithful_dino_config`` (it co-sets them); ``dino_lat_lon_grid``
    # raises if the frame is inconsistent. Gated by
    # scripts/validate/ocean_fidelity/dino_1226/nemo_dino_mesh_gate.py.
    nemo_faithful_grid: bool = False
    channel_lat_south_deg: float = -65.0  # southern edge of re-entrant channel
    channel_lat_north_deg: float = -45.0  # northern edge of re-entrant channel
    channel_width_deg: float = 20.0       # Δφ_c in eq A4 (= |lat_n - lat_s|)

    # ------------------------------------------------------------------
    # Reference physical constants used by the paper (Table 1)
    # Different from project defaults; kept as scheme parameters for
    # paper-fidelity replication (rho_0 differs from constants.rho_ocean
    # by ~0.1%, c_p differs from constants.c_sw by ~0.05%).
    # ------------------------------------------------------------------
    rho_0: float = 1026.0          # Boussinesq reference density [kg/m³]
    c_p: float = 3991.86           # Specific heat capacity [J/(kg·K)]
    # Gravitational acceleration [m/s²].  Defaults to legoESM's canonical Earth
    # value; the NEMO oracle cards pin NEMO's STANDARD gravity via
    # core.ocean_constants.NEMO_CONSTANTS_CONFIG (phycst.F90:38).  The two
    # differ by 5.0e-5 relative, which enters EVERY buoyancy term -- on the DINO
    # y5 twin that single constant WAS the entire remaining N^2 residual against
    # NEMO's own dumped rn2b (median rel err 4.95e-05 -> 6.96e-06, #1226).
    g: float = constants.g
    # Earth rotation rate [rad/s], feeds f = 2*omega*sin(lat) at grid
    # construction (create_mercator_grid). Defaults to legoESM's canonical
    # (rounded) value; the NEMO oracle card pins NEMO's own value via
    # core.ocean_constants.NEMO_CONSTANTS_CONFIG (phycst.F90:91, the
    # non-key_cice sidereal-day branch DINO takes: omega = 2*pi/rsiday --
    # :89 is the key_cice literal, which DINO does NOT take and which this
    # preset used to carry). legoESM's rounded
    # constants.Omega is a 4-sig-fig rounding of the SAME physical constant,
    # not a different convention -- global constants.Omega is left alone
    # (125 call sites across atm/ocean/ice, canaried by
    # test_mle_faithful.py) since only the oracle recipe needs the extra
    # digits.  const-ok: the relative rounding gap enters the Treguier
    # ldf_eiv Rossby radius zRo = 0.4*zn/|f| LINEARLY and
    # zaeiw = zRo^2*T^-1 QUADRATICALLY (measured on NEMO's own dumped
    # zn/zah/zhw/wslpi/wslpj fed through this exact formula, #1226) -- the
    # single identified cause of the ldf_eiv kappa (aeiu) amplitude bias
    # (ratio 1.000608, corr already 1.0).
    omega: float = constants.Omega

    # T/u-face horizontal metric convention (#1226) fed to
    # LatLonCGridOceanConfig.metric_convention (see that field's docstring in
    # state.py for the NEMO usr_def_hgr.F90 citation + the #516 shared-metric
    # contract). Default "exact" is BIT-IDENTICAL to every prior DINO run;
    # only the nemo_dino_kamm/_mlf DINO_RECIPES cards set "nemo_isotropic".
    metric_convention: str = "exact"

    # One-variable reconstruction of the #1455 V-face Mercator defect.
    # ``nemo_vpoint`` is production: e1v is evaluated at NEMO's own V-point
    # latitude. ``legacy_tracer_midpoint`` is retained for frozen A/B arms and
    # changes only dx_v, not the rest of the horizontal metric stack.
    vface_zonal_metric_evaluation: str = "nemo_vpoint"

    # Where the vertex Coriolis is EVALUATED (#1455).  "cell_average"
    # (default, BIT-IDENTICAL to every prior DINO run) averages the two
    # adjacent tracer rows; "face_latitude" evaluates f AT the v-face
    # latitude, which is NEMO's own ff_f convention (2*omega*sin(gphif)).
    # Measured against NEMO's dumped ff_f on the DINO mesh, the cell average
    # is low by a median 3.6e-05 relative once the rotation rate is divided
    # out (coriolis_omega_routing_audit.py). Threaded into
    # LatLonCGridOceanConfig.coriolis_placement below; the bridged oracle lane
    # must ALSO pass it to bridge_nemo_to_legoesm_topo, which is where that
    # lane's geometry is built.
    coriolis_placement: str = "cell_average"

    # ------------------------------------------------------------------
    # Bathymetry (Appendix A, Zenodo namelist)
    # b = g_φ · g_λ · (H_deep - H_shallow) + H_shallow  per the
    # implementation note in the plan (deep at interior, shallow at
    # boundary). The naming here is intentionally clearer than the
    # paper's "H_max"/"H_min".
    # ------------------------------------------------------------------
    H_deep: float = 4000.0         # max depth (deep basin) [m]; namelist rn_H
    H_shallow: float = 2000.0      # min depth (at coast) [m]; namelist rn_hborder
    s_lambda_inv_deg: float = 1.0 / 3.0   # zonal slope param 1/rn_distLam = 1/3 deg⁻¹
    # rn_slp_cha (channel-boundary slope tapering) is intentionally NOT
    # ported: paper Fig 1 reproduction is visually correct without it
    # at our resolution. If a future visual regression shows it matters,
    # add a `channel_wall_slope: float = 1.5` field and thread into
    # `_exp_bathy` for the channel-band tapering.

    # Sill (Scotia Ridge analog), eq. A5 + namelist
    sill_lon_m_deg: float = -50.0  # λ_m, anchored at western wall (Drake Passage)
    sill_lat_m_deg: float = -55.0  # φ_m, mid-channel latitude
    sill_gaussian_width_s: float = 4.0    # rn_ds_width [degrees]
    H_sill: float = 2500.0                # rn_ds_depth [m]

    # No Mid-Atlantic Ridge (paper Sect 2.2 explicitly excludes; namelist
    # rn_mr_* are test scaffolding — see decisions log 2026-05-14).

    # ------------------------------------------------------------------
    # Vertical grid (Appendix C, eq. C3)
    # z(k) = a₂ + a₁·k + a₀·a_cr·ln(cosh((k - k_th)/a_cr))
    # ------------------------------------------------------------------
    n_levels: int = 36             # K, number of full levels
    dz_min: float = 10.0           # Δz_min, top-layer thickness [m]
    k_th: int = 35                 # k_th, inflection level index
    a_cr: float = 10.5             # stretching parameter

    # ------------------------------------------------------------------
    # Surface forcing — wind (Sect 2.3, eq 7; cubic-Hermite smooth-step
    # tau_u(φ) interpolated through the (lat, tau) knots below.
    # ------------------------------------------------------------------
    wind_tau_lats_deg: tuple[float, ...] = (
        -70.0, -45.0, -15.0, 0.0, 15.0, 45.0, 70.0,
    )
    wind_tau_values: tuple[float, ...] = (
        0.0, 0.2, -0.1, -0.02, -0.1, 0.1, 0.0,
    )  # [N/m²]
    # Arithmetic/interval convention for the analytic profile.  The complete
    # NEMO cards select ``nemo_literal``; the default preserves every other
    # DINO consumer's existing arrays byte-for-byte.
    dino_wind_profile_evaluation: str = "factored_smoothstep"

    # ------------------------------------------------------------------
    # Surface forcing — restoring (Sect 2.3, eqs 8-9; Appendix B eqs B1-B2)
    # Paper uses heat-flux coefficients (W/m²/K and kg/m²/s); the DINO
    # module converts these to timescales internally per layer thickness.
    # ------------------------------------------------------------------
    A_theta: float = 40.0          # T-restoring heat flux coefficient [W/m²/K]
    A_S: float = 3.858e-3          # S-restoring salt flux coefficient [kg/m²/s]
    L_phi_deg: float = 140.0       # meridional extent for cosine profile [deg]

    # Restoring profile values (annual-mean equivalents of eqs B1-B4)
    T_star_eq: float = 27.0        # equatorial target T [°C]
    T_star_n_mean: float = 5.0     # northern boundary target T (annual mean of B3)
    T_star_s_mean: float = -0.5    # southern boundary target T (annual mean of B4)
    # Seasonal T* amplitudes (usrdef_sbc.F90 case 4: T*_s = mean_s - amp_s*c2,
    # T*_n = mean_n + amp_n*c2 with c2 the 21-July-phased cosine).  The
    # oracle hard-codes 0.5 / 3.0 (asymmetric: mild southern, strong
    # northern seasonal swing).
    T_star_seasonal_amp_s: float = 0.5
    T_star_seasonal_amp_n: float = 3.0
    # usrdef_sbc taum westerly boost ("Boost in westerlies for TKE"):
    # taum = |utau| * 1.3 where utau > 0 — TKE surface input only.
    taum_westerly_boost: float = 1.3
    # Run the analytic forcing with the oracle's annual cycle (ln_ann_cyc):
    # T* and Q_sr recomputed per step from the 360-day-year phases.  False
    # (historical default) keeps the precomputed annual-mean arrays
    # bit-exact.  Requires the caller to thread t_seconds into
    # apply_dino_*_surface_forcing (run_dino does).
    forcing_annual_cycle: bool = False
    # Route the wind stress THROUGH model.step(surface_forcing=...) (the
    # dynamics-core external-tau block) instead of the post-step Euler
    # kick, so the TKE closure receives the surface stress (NEMO's taum
    # channel, including the usrdef x1.3 westerly boost that feeds TKE
    # but NOT the momentum).  False (default) keeps the historical
    # post-step wind application bit-exact.
    wind_through_step: bool = False
    # NEMO dynzdf wind placement (the last composition item): deposit the wind
    # stress in the TOP CELL of the implicit vertical solve's RHS
    # (dynzdf.F90:326-335) instead of an explicit surface kick, with the wind's
    # depth-mean carried by F_slow for the barotropic substeps (NEMO zu_frc,
    # dynspg_ts.F90 ~L360).  Requires wind_through_step=True (the stress must
    # reach model.step's surface_forcing).  Default False = prior behaviour.
    surface_stress_implicit: bool = False
    # NEMO trasbc.F90:152-153 surface-flux divisor (#1226): NEMO divides the
    # MLF-averaged non-solar T/S flux by the LIVE top-cell thickness
    # ``e3t(:,:,1,Kmm) = e3t_0*(1+r3t)`` (``r3t = ssh/ht_0``, domqco.F90:160)
    # under ``key_qco`` -- legoESM's T/S restoring instead divided by the
    # STATIC ``z_coord.dz_ref[0]``, measured off by ratio 0.99993829 (tem) /
    # 0.99995924 (sal) on the RUN_GDB kt=57601 twin
    # (scripts/validate/ocean_fidelity/dino_1226/surface_flux_divisor_probe.py).
    # "static" (DEFAULT, bit-identical legacy) keeps the fixed reference
    # thickness -- every existing DINO run (paper-faithful and prior NEMO
    # cards) is unaffected. "nemo_live" rescales the restoring + Q_sr-
    # subtraction tendency by the live r3t stretch (eos.nemo_r3t_stretch,
    # reused verbatim -- not re-derived) so the SAME single-division
    # structure as trasbc.F90 applies. Only the ``nemo_dino_kamm``/
    # ``nemo_dino_kamm_mlf``-family exactness presets set "nemo_live".
    # Unknown value raises (dispatch hardening).
    surface_flux_divisor: str = "static"
    # NEMO traqsr.F90:665-712 qsr_2BD LIVE gdepw ladder (#1226, LADDER FAMILY
    # 5th site alongside compute_ocean_rho / nemo_bn2_live_ladders /
    # surface_flux_divisor): qsr_2BD evaluates the two-band absorption profile
    # at the LIVE (z*-stretched) w-level depth ``gdepw(k+1,Kmm) = gdepw_0*
    # (1+r3t)`` (domzgr_substitute.h90:139, r3t=ssh/ht_0 domqco.F90:160) --
    # legoESM's shortwave_penetration_tendency instead used the STATIC
    # ``z_coord.z_half_ref``, measured off by all-levels pointwise-|rel|
    # err_norm median 2.022e-05 on the RUN_GDB kt=57601 twin
    # (scripts/validate/ocean_fidelity/dino_1226/tra_sbc_tem_piece_decompose.py
    # Part 2b). "static" (DEFAULT, bit-identical legacy) keeps the fixed
    # reference ladder -- every existing DINO run is unaffected. "nemo_live"
    # feeds shortwave_penetration_tendency's z_half_stretch= the SAME
    # eos.nemo_r3t_stretch factor surface_flux_divisor="nemo_live" uses
    # (reused verbatim -- not re-derived), shrinking the residual to
    # err_norm median 4.979e-07 (~40x, below the c_p-truncation floor).
    # Only the ``nemo_dino_kamm``/``nemo_dino_kamm_mlf``-family exactness
    # presets set "nemo_live". Unknown value raises (dispatch hardening).
    shortwave_penetration_ladder: str = "static"
    # NEMO trasbc.F90 surface-flux TIME-LEVEL PLACEMENT (#1492): NEMO's
    # tra_sbc writes sbc_tsc into the tracer RHS accumulator ts(Krhs) at Nnn
    # (stpmlf.F90:342 ``CALL tra_sbc(kstp, Nnn, ts, Nrhs)``), which then enters
    # the leap-frog combine ``pt(Kaa) = e3t(Kbb)*pt(Kbb) + 2dt*e3t(Kmm)*pt(Krhs)``
    # (trazdf.F90:272-273) alongside advection/diffusion -- i.e. the surface
    # flux is folded into the SAME 2dt-weighted RHS as everything else, based
    # off Kbb.  legoESM's ``apply_dino_lat_lon_surface_forcing`` instead writes
    # its increment directly onto the "now" state OUTSIDE model.step, before
    # ``_leapfrog_step`` ever runs -- so it lands on BOTH sides of the
    # explicit combine's ``(state_expl.T - state.T)`` difference and cancels
    # there, entering the trajectory only through the Asselin filter's "now"
    # weight.  Global-closure audit (#1492 0.1): this retains only
    # ~0.444 (= 4/9 at gamma=0.1) of the applied flux per step.  CLOSED FORM
    # (derived independently in the #1492 review, eigen-decomposition of the
    # 2-state [T_before, T_now] Asselin/leapfrog recursion, eigenvalues 1 and
    # 2*gamma-1):
    #     retention(gamma) = (1 - 2*gamma) / (2 * (1 - gamma))
    # -> 4/9 at gamma=0.1, 1/2 as gamma->0.  NOTE: an earlier revision of this
    # comment labelled it "1/(1+2*gamma)" -- that is WRONG (0.833 at
    # gamma=0.1); the measured value is 4/9 = 0.4445 (residual
    # coefficient -0.556, R2 0.9998, same for heat AND salt -- confirmed by
    # closed-form recursion match in the 0.1 follow-up, see
    # global_closure_audit.py).
    # "applied_now" (DEFAULT, bit-identical legacy): apply_dino_lat_lon_
    # surface_forcing mutates T/S directly, called by the driver before
    # model.step() -- every existing DINO run/twin/card is unaffected.
    # "leapfrog_rhs" (NEW, faithful): apply_dino_lat_lon_surface_forcing
    # returns the surface tendency RATE instead of a mutated state; the
    # driver passes it to model.step(..., external_tracer_rate=(dT_dt,dS_dt))
    # so it is summed into the EXPLICIT tendency (tend.dT_dt/dS_dt) on the
    # Nnn advective pass ONLY (_step_impl's ``_external_tracer_rate`` kwarg,
    # matching tra_sbc's Nnn-only call) -- i.e. it becomes part of the SAME
    # 2dt*RHS the leap-frog combine already applies, exactly like NEMO.
    # Requires outer_integrator="leapfrog"; unknown value raises (dispatch
    # hardening).
    surface_tendency_placement: str = "applied_now"
    # NEMO dynzdf composition (#1226): see LatLonCGridOceanConfig.zdf_drag_in_matrix
    # / zdf_baroclinic_only docstrings for the full transcription. Threaded
    # 1:1 (same field names) to the model config. Default False on both =
    # bit-identical.
    zdf_drag_in_matrix: bool = False
    zdf_baroclinic_only: bool = False
    # Final dynzdf/trazdf matrix and recurrence evaluation.  Historical cards
    # retain the normalised shared Thomas path; the NEMO cards select the
    # literal source order in their recipe.
    zdf_implicit_solver_evaluation: str = "shared_thomas"
    # NEMO dyn_drg in-subcycle barotropic drag (#1226): see
    # LatLonCGridOceanConfig.barotropic_drag_substep. Threaded 1:1.
    # Requires zdf_drag_in_matrix=True + zdf_baroclinic_only=True (NEMO's
    # DINO composition ln_drgimp=T + ln_dynspg_ts=T). Default False =
    # bit-identical.
    barotropic_drag_substep: bool = False
    # NEMO ln_bt_fw=.FALSE. centred barotropic slow forcing (#1226 item 3):
    # see LatLonCGridOceanConfig.barotropic_forcing_centred docstring.
    # Threaded 1:1. Requires outer_integrator="leapfrog" (validated at model
    # construction) -- only the nemo_dino_kamm_mlf card sets this True; the
    # FE nemo_dino_kamm card has no NEMO ln_bt_fw=.FALSE. counterpart (FE
    # runs the forward branch, ln_bt_fw=T, which is already what lego's
    # uncentred F_slow matches). Default False = bit-identical.
    barotropic_forcing_centred: bool = False
    # EEN barotropic-Coriolis coefficient seed level (#1226 item 4): see
    # BarotropicConfig.barotropic_een_seed docstring. "window_start"
    # (default, bit-identical) = lego's legacy freeze at the integration's
    # own seed thickness (Nbb under the MLF before-level seed); "nemo_kmm" =
    # NEMO's dyn_cor_2D_init(Kmm) NOW-thickness freeze (dynspg_ts.F90:355 +
    # :1349-1379). Only differs from the default under the MLF leapfrog, so
    # only the nemo_dino_kamm_mlf card flips it.
    barotropic_een_seed: str = "window_start"
    # 3-D momentum depth-mean reconciliation target (NEMO dyn_spg_ts N6): see
    # BarotropicConfig.barotropic_reconcile_target docstring. "velocity_avg"
    # = the primary/velocity boxcar mean, which is ALSO what NEMO's surviving
    # (committed) reconciliation aims at on this configuration -- uu_b(Kaa)
    # under ln_dynadv_vec=.TRUE.; "transport_avg" = NEMO's un_adv*r1_hu(Kmm)
    # secondary/transport mean (dynspg_ts.F90:1170-1172), which NEMO installs
    # mid-step and then UNDOES at stpmlf.F90:787-790. No card flips it away
    # from the default any more: the nemo_dino_kamm_mlf card pins
    # "velocity_avg" EXPLICITLY, together with barotropic_after_reconcile,
    # because the two are one choice (#1455 R6, see the card).
    barotropic_reconcile_target: str = "velocity_avg"
    # NEMO's SECOND depth-mean reconciliation, mlf_baro_corr (cfgs/DINO/MY_SRC/
    # stpmlf.F90:754-765): see BarotropicConfig.barotropic_after_reconcile.
    # "off" (default, bit-identical) = legoESM's single in-solve reconciliation
    # only; "nemo_mlf_baro_corr" adds NEMO's after-dyn_zdf site, which discards
    # the implicit vertical solve's column-mean deposit. (NOT an "after
    # thickness" change: NEMO's weighting is time-level independent -- the
    # key_qco free-surface factor cancels only algebraically; round 49 requires
    # its executed live reduction and reciprocal for last-bit equality.)
    # Matching NEMO
    # needs it TOGETHER with barotropic_reconcile_target="velocity_avg"; the
    # nemo_dino_kamm_mlf card ships that pair (#1455 R6 arm D). It is one of
    # the two arms that take the 90-day acceptance gate from 4/5 to 5/5 -- and
    # the FAITHFUL one; the other (arm B) is not shipped, see the card.
    # MARGIN CAVEAT, recorded (4d531d5da retraction 4c): arm D's FIFTH gate
    # pass carries 0.044 Sv of margin, LESS THAN ONE noise floor -- and that
    # 0.091 Sv floor is a 3-member estimate taken on TEN-YEAR branches and
    # transferred to 90-DAY runs without the transfer ever being validated.
    # "5/5" here means "the gate is no longer failing", not "the twin is
    # finished". Every other card leaves it "off".
    barotropic_after_reconcile: str = "off"
    S_star_eq: float = 37.25       # equatorial target S [g/kg]
    S_star_n: float = 35.1         # northern boundary target S [g/kg]
    S_star_s: float = 35.0         # southern boundary target S [g/kg]
    S_star_eq_dip_amp: float = 1.25       # equatorial Gaussian dip amplitude (eq B2)
    S_star_eq_dip_sigma_deg: float = 7.5  # equatorial Gaussian dip width [deg]

    # ------------------------------------------------------------------
    # Solar radiation (eq B5; annual-mean used in Phase 1, full seasonal
    # form deferred to Phase 5)
    # ------------------------------------------------------------------
    Q_sr_amp: float = 230.0                 # peak insolation [W/m²]
    solar_declination_amp_deg: float = 23.5  # declination amplitude (used by
                                            # full B5; annual mean integrates
                                            # over this internally)

    # Jerlov type I shortwave penetration (Sect 2.3 of paper). The
    # ShortwavePenetrationConfig in legoESM has matching defaults —
    # we just request water_type="I" downstream.
    jerlov_water_type: str = "I"

    # ------------------------------------------------------------------
    # Vertical mixing — KPP + enhanced-diffusion convection.
    # Paper uses TKE; we use KPP (decisions log 2026-05-14).
    # Background values match paper namelist (rn_avm0, rn_avt0).
    # ------------------------------------------------------------------
    A_v_bg: float = 1.2e-4         # background vertical viscosity [m²/s]
    K_v_bg: float = 1.2e-5         # background vertical diffusivity [m²/s]
    K_conv: float = 100.0          # enhanced-diffusion convective K [m²/s] (rn_evd)
    # NEMO nn_evdm=1 (DINO namelist): the enhanced vertical diffusion applies
    # to tracers AND momentum. Effective only when the vertical-mixing closure
    # is NOT kpp (KPP carries its own interior convective viscosity — the
    # k_profiles guard rejects nu_conv under kpp to avoid double-counting;
    # NEMO likewise pairs EVD with TKE, never KPP). MPAS is tracer-only
    # (edge-momentum convective mixing needs a TRiSK reconstruction) — the
    # MPAS path keeps nu_conv=0 regardless.
    # NOTE: this default CHANGES the historical --vmix constant/tke lat-lon
    # baselines (they previously ran tracer-only EVD; the pre-2026-07
    # stability numbers — constant NaN d231, tke NaN d226/d39 — were measured
    # WITHOUT momentum EVD). Reproduce those with --evd-momentum off.
    evd_on_momentum: bool = True   # NEMO nn_evdm=1 (momentum EVD, non-kpp closures)
    # Vertical-mixing turbulence closure. The paper (Kamm et al. 2025) uses the
    # NEMO TKE scheme (Blanke & Delecluse 1993); "tke" selects our TKE closure
    # configured to the paper (background visc/diff = A_v_bg / K_v_bg, convective
    # ceiling K_conv, constant background, prandtl_mode="constant"). DINO lat-lon
    # has TWO SW channel∩wall-corner (lat −69.7/lon −49.5, wind τ→0) surface-u
    # instabilities (DIAGNOSED 2026-06-30, _diag_dino_tke_blowup.py):
    #   (A) day ~39, TKE-specific, VISCOSITY-SENSITIVE — the ``tke_momentum_visc_bg``
    #       floor (below) damps it (sweep 1.2e-4→d39, 5e-4→>90d).
    #   (B) day ~230, scheme-GENERAL (NaNs tke AND "constant"), VISCOSITY-INSENSITIVE
    #       (5e-4/1e-3/2e-3 all NaN ~d226-236) — a deep corner numerical mode,
    #       analogous to the MPAS southern-channel one. NOT fixable by viscosity.
    # So with the floor, "tke" runs to ~day 226 (good for the laminar sub-annual
    # spin-up comparison) but is NOT multi-year-stable; only "kpp" (strong surface
    # mixing suppresses BOTH) is multi-year-stable, and stays the DEFAULT. The
    # tracer background K_v_bg is untouched, so the thermocline comparison is
    # unaffected. Set per run via --vmix.
    vmix_scheme: str = "kpp"       # "kpp" (multi-year-stable default) | "tke" (paper, ~226d)
    # TKE-only momentum-viscosity background [m²/s], a FLOOR applied (max with
    # A_v_bg) ONLY when vmix_scheme="tke" — see ``A_v_bg_effective``. 5e-4 (4×
    # the paper's 1.2e-4) damps the day-39 instability (A); raising it further
    # does NOT help instability (B) (2e-3 still NaNs ~d236), so 5e-4 is the
    # chosen floor. kpp/constant are unaffected (they keep the paper A_v_bg).
    tke_momentum_visc_bg: float = 5.0e-4
    # TKE tracer/momentum Prandtl selection. False (default): constant Pr=10
    # (Prandtl_tke0), byte-identical to the legacy DINO tke path and all other
    # recipes. True (nemo_dino_kamm): NEMO zdftke nn_pdl=1 — the Richardson-
    # dependent inverse Prandtl pdlr=max(0.1, ri_cri/max(ri_cri,Ri)) with
    # ri_cri=2/(2+rn_ediss/rn_ediff)=2/(2+c_eps/c_k) (zdftke.F90:399,772), so
    # Pr=1/pdlr=clamp(Ri/ri_cri,1,10). Reproduced EXACTLY by prandtl_mode=
    # "richardson" with prandtl_ri_coeff=1/ri_cri (see _dino_vertical_mixing_config;
    # test_nemo_recipe.test_nemo_tke_prandtl_bit_reproduces_nemo_pdl). Interior
    # (Ri>>ri_cri) drops avt toward 0.1·avm; convecting columns (Ri<0) give
    # Pr=1 (avt tracks the large convective avm).
    tke_prandtl_ri: bool = False

    # ------------------------------------------------------------------
    # Equation of state. The paper (Kamm et al. 2025) uses NEMO's
    # "simplified" S-EOS (Roquet et al. 2015, np_seos) with the DINO
    # coefficients (a0=0.165, b0=0.76554, λ1=0.06, μ1=1.4970e-4
    # thermobaric; λ2=μ2=ν=0, T0=10°C, S0=35). "nemo_seos" selects exactly
    # that oracle EOS — NemoSEOSConfig's defaults ARE the DINO coefficients
    # (mirroring how "veros_gsw" carries the global_4deg oracle coefficients
    # in its default config), so no per-experiment EOS-config threading is
    # needed. The legoESM default is "wright" (Wright 1997 full nonlinear
    # EOS) — a documented fidelity gap vs NEMO alongside the vmix closure.
    # Set per run via --eos.
    # ------------------------------------------------------------------
    eos: str = "wright"            # "wright" (legoESM default) | "nemo_seos" (paper/oracle)
    # EOS depth argument: "insitu" (pressure-based, legoESM default) or "geometric"
    # (NEMO gdept). The DINO tendency certificate (docs/ocean/fidelity/
    # dino_tendency_certificate.md) showed "geometric" is REQUIRED for the S-EOS
    # to match NEMO's rhd (the thermobaric μ1·zh term uses the geometric depth;
    # "insitu" gave a 10× worse depth-proportional error). So the nemo_paper
    # (paper/oracle) recipe sets "geometric"; other recipes keep "insitu".
    eos_depth: str = "insitu"

    # Convective adjustment (enhanced vertical diffusion) trigger fidelity.
    # NEMO's zdfevd is a HARD switch: it applies rn_evd (=K_conv) wherever the
    # local Brunt-Vaisala frequency rn2 < 0, and exactly ZERO otherwise. The
    # legoESM default is a differentiable sigmoid of N^2 (smooth_transition),
    # which LEAKS ~O(K_conv) mixing into weakly-STABLE water (N^2~+1e-6 s^-2) that
    # NEMO never mixes — over-eroding the thermocline (62-day matched-grid check:
    # basin-mean T@262m 8.78 vs NEMO 9.50; the hard step restores 9.55-9.57).
    # NEMO's rn2 is eosbn2 ``bn2`` (eosbn2.F90:1459-1467), which legoESM
    # transcribes EXACTLY as n2_mode="nemo_bn2" -- that is what the
    # nemo_dino_kamm cards select. n2_mode="adiabatic" is the parcel-
    # displacement static stability (Veros form); it is CLOSE to bn2 in
    # magnitude but NOT equivalent for the sign test the EVD trigger performs
    # (48 missed interfaces out of NEMO's 60845 -- see the retraction block on
    # the nemo_dino_kamm card). nemo_paper still selects "adiabatic"; other
    # recipes keep the smooth legoESM default.
    # See docs/ocean/fidelity/dino_tendency_certificate.md.
    convection_smooth_transition: bool = True   # False = NEMO hard rn2<0 switch
    convection_n2_mode: str = "insitu"          # "nemo_bn2" = NEMO eosbn2 rn2
    # NEMO zdfevd threshold (zdfevd.F90): EVD fires where the N² <= -1e-12 —
    # a small NEGATIVE threshold that ignores marginally-neutral interfaces
    # (vs the legoESM default 0.0). Default 0.0 keeps other recipes unchanged;
    # nemo_paper sets NEMO's -1e-12. (NEMO's full switch is the two-time-level
    # MIN(rn2, rn2b) <= -1e-12; the rn2b hysteresis is entangled with the TKE
    # n2_before_advection + adiabatic-N² sequencing — a TKE-closure axis, and
    # measurably nil at the 62-day state — so it is characterised, not shipped
    # here. See docs/ocean/fidelity/dino_tendency_certificate.md.)
    convection_n2_threshold: float = 0.0        # -1e-12 = NEMO rn_evd threshold
    # NEMO's full EVD switch is the two-time-level MIN(rn2, rn2b) <= -1e-12
    # (zdfevd.F90:119) — Phase-2 #1317 T25 ships this as
    # ``EnhancedDiffusionConfig.two_level_trigger`` (elementwise max of the
    # now/before coefficients — equivalent to the MIN-N² trigger for a hard
    # threshold), enabled on the nemo_dino_kamm card below.
    # TKE static-stability trigger. Default "insitu" (BIT-IDENTICAL legacy).
    # NEMO's zdftke consumes the SAME rn2 (eosbn2 bn2) as zdfevd — select
    # "nemo_bn2" to feed the TKE buoyancy the exact bn2 N². The nemo_dino_kamm
    # cards select it for BOTH consumers; other recipes keep the legacy
    # default. (The former note here, that bn2 and the "adiabatic" parcel N²
    # agree to ~9e-7 s^-2 and so the choice is immaterial, is RETRACTED — see
    # the retraction block on the nemo_dino_kamm card.)
    tke_n2_mode: str = "insitu"                 # "nemo_bn2" = NEMO eosbn2 rn2
    # NEMO's step-entry (Nnow) N² sequencing (bn2 computed BEFORE tra_adv,
    # stpmlf.F90:186-190) — Phase-2 #1317 T5. Consumed by BOTH zdfevd (via
    # convection_n2_mode) and zdftke (via tke_n2_mode); wires the SAME
    # entry-state T/S override into both triggers when set on the
    # nemo_dino_kamm card. Default False = BIT-IDENTICAL (post-advection
    # mid-step T/S, the prior legoESM behaviour).
    n2_before_advection: bool = False
    # ------------------------------------------------------------------
    # NEMO zdftke closure-IDENTITY axes (Kamm 2025 DINO, namzdf_tke ref
    # defaults). Every default below reproduces the PRIOR DINO TKE behaviour
    # byte-for-byte (Mode-B diagnostic, Veros mixing length + surface flux BC +
    # Gaspar amplitude + backward-Euler dissipation); the nemo_dino_kamm(+_mlf)
    # card flips them to the NEMO-faithful values. Reachable via --recipe and
    # dict-validated --config (the tke_n2_mode precedent — no per-field flag).
    # See zdftke.F90 + cfgs/DINO namzdf_tke and docs/ocean/fidelity.
    # ------------------------------------------------------------------
    # PROGNOSTIC en stepped at the model dt (NEMO tke_tke), carried on
    # state.tke, vs the legoESM Mode-B diagnostic equilibrium (dt=86400, 3 it).
    tke_prognostic: bool = False                # True = NEMO prognostic en
    # Mixing-length construction: 2 = Veros Bougeault-Lacarrere (legacy);
    # 3 = NEMO nn_mxl=3 lup/ldown |dl/dz|<=e3t sweeps + ln_mxl0 wind anchor.
    tke_mxl_choice: int = 2                      # 3 = NEMO nn_mxl=3
    # Surface TKE BC: "veros_flux" (Neumann wind-work flux) vs "nemo_dirichlet"
    # (NEMO en(1)=MAX(rn_emin0, rn_ebb·taum/rho0), zdftke.F90:265).
    tke_surface_bc: str = "veros_flux"          # "nemo_dirichlet" = NEMO
    # Kolmogoroff dissipation discretization: "backward_euler" (fully implicit)
    # vs "nemo_1p5_split" (NEMO zdftke zfact2/zfact3 1.5/0.5 semi-implicit).
    tke_dissipation: str = "backward_euler"     # "nemo_1p5_split" = NEMO
    # K amplitude convention: "gaspar_sqrt2e" (K=c_k·l·sqrt(2e), legacy) vs
    # "veros_sqrte" (K=c_k·l·sqrt(e)) — NEMO avm=rn_ediff·zmxlm·SQRT(en)
    # (zdftke.F90:713) is EXACTLY veros_sqrte (gaspar over-mixes by sqrt(2)).
    tke_kappa_convention: str = "gaspar_sqrt2e"  # "veros_sqrte" = NEMO
    # TKE self-diffusion Schmidt coefficient (alpha_tke). Gaspar/Veros use 30;
    # NEMO zdftke diffuses en with 0.5·(avm[k+1]+avm[k]) (zdftke.F90:406-410),
    # i.e. alpha_tke=1.0. None = keep the TKEConfig default (30).
    tke_alpha: float | None = None              # 1.0 = NEMO en self-diffusion
    # ----- Phase-2 #1317 Tier A: the ranked structural suspects -----
    # T3 — surface TKE BC PLACEMENT: NEMO holds en(1) at z=0 and SOLVES the
    # tridiagonal from jk=2 (the first INTERIOR w-level, zdftke.F90:264,
    # 403-410); the prior legoESM Dirichlet placement pins the CARRIED
    # interior interface 0 itself — one w-level too deep (probe:
    # avt(30m)~50x NEMO with placement held as the only variable).
    # "nemo_z0" prepends a virtual z=0 row so interior interface 0 becomes
    # a genuinely SOLVED row, matching NEMO exactly.
    tke_surface_bc_level: str = "interior_pinned"  # "nemo_z0" = NEMO
    # T23 — background COMPOSITION: NEMO's avm/avt/avs backgrounds are
    # MAX-only floors (zdftke avm=max(...,avm0), zdfevd REPLACES where
    # unstable); legoESM's default ADDS the model-level A_v/K_v floor on
    # top of the closure's own (already-floored) output, doubling the
    # stable-thermocline background.
    vmix_background_mode: str = "additive"       # "nemo_max_floor" = NEMO
    # T6 — buoyancy SINK discretization: NEMO subtracts avt·rn2·dt fully
    # EXPLICITLY using the previous-step avt (zdftke.F90:417-418), with the
    # post-solve floor clamping negative overshoot; legoESM's default
    # linearises the stable-branch sink IMPLICITLY on the diagonal (a
    # softer asymptotic decay vs NEMO's sharper clamp-to-floor cutoff).
    tke_buoyancy_sink: str = "implicit_linearized"  # "nemo_explicit" = NEMO
    # ----- Phase-2 #1317 Tier B: one-line card flips (knobs pre-existed) -----
    # T25 — EVD two-time-level trigger: NEMO's zdfevd fires on
    # MIN(rn2, rn2b) <= threshold (zdfevd.F90:119); requires
    # n2_before_advection=True to give the "before" state genuine content
    # (otherwise before==after and the flag is a no-op).
    convection_two_level_trigger: bool = False   # True = NEMO MIN(rn2,rn2b)
    # Time levels the two MIN(rn2, rn2b) arms are evaluated at. NEMO builds
    # BOTH from the Nnn geometry — rn2b from the Nbb tracers, rn2 from the Nnn
    # tracers (MY_SRC/stpmlf.F90:186-187) — whereas legoESM's leap-frog hands
    # the mixing coefficients the post-explicit Kaa state (Kaa tracers AND Kaa
    # eta). "nemo_now_before" restores NEMO's pair; only the MLF card (which
    # carries a genuine Nbb level) sets it. Default keeps every other recipe
    # BIT-IDENTICAL.
    convection_evd_n2_time_level: str = "solver_state"
    # How zdfevd COMPOSES with the background and the closure.  NEMO
    # REPLACES the assembled avt by rn_evd where the trigger fires
    # (zdfevd.f90:107-110, run at zdfphy.f90:359 AFTER the closure copy at
    # :348-351) and, with nn_evdm = 1 as DINO's deck sets, the assembled avm
    # too (:121, :133-135).  legoESM's historical composition ADDS.  A card
    # whose trigger is NEMO's own (convection_n2_mode="nemo_bn2") must state
    # this -- unset raises (decision 94); every other recipe keeps "additive".
    convection_evd_composition: str = ""
    # ----- Phase-2 #1317 Tier C: small faithful items -----
    # T8 — Prandtl chain: NEMO's EXACT zri=rn2b*avm/(sh2+bshear) form
    # ("nemo_ri"), not Veros's own Ri=N2/shear_sq ("richardson", missing
    # the avm factor — see tke_prandtl_ri below, now wired to "nemo_ri").
    # T18/T19 — non-NEMO recipes retain their configured mixing-length floor.
    # NEMO choices derive rmxl_min from c_k/tke_background in the shared TKE
    # implementation (shipped zdftke.F90:845-847), so this field is not a
    # hidden NEMO-card choice.
    tke_mxl_min_m: float = 1.0e-8                # non-NEMO configured floor
    # NEMO rmxl_min arm (zdftke.F90:841-848).  False (DEFAULT, main's
    # behaviour): the floor IS tke_mxl_min_m.  True: DINO sets no ln_zdfiwm, so
    # namelist_ref:1200 leaves it .FALSE. and zdf_tke_init DERIVES
    # rmxl_min = 1e-6/(rn_ediff*SQRT(rn_emin)) = 1e-2 m (:846).  Only the NEMO
    # DINO cards select it; a generic DINO recipe keeps its configured floor.
    tke_nemo_derived_mxl_min: bool = False
    tke_nemo_mxl0_rmxl_min_overwrite: bool = False
    # zdftke.F90:602 evaluates the ln_mxl0 anchor on taum*tmask(:,:,1);
    # :640-642 is the rn_mxl0 floor that follows it.
    # Only the NEMO DINO cards select the masked statement.
    tke_nemo_mxl0_surface_tmask: bool = False
    # T18b — DRY-w-point TKE: NEMO closes tke_tke with
    # `en = MAX(en,rn_emin) * wmask` (cfgs/DINO/MY_SRC/zdftke.F90:565 =
    # upstream src/OCE/ZDF/zdftke.F90:469), so en is EXACTLY 0 below the
    # seafloor. legoESM kept the MAX and DROPPED the `* wmask`, so its
    # post-solve en there is tke_background (>0). tke_avn's buoyancy-length
    # line (:759 / :651) carries no wmask, so NEMO's dry w-rows sit at exactly
    # rmxl_min (l_int ~ 10^3 m in legoESM) while the nn_mxl=3 ldown sweep
    # (:799-812 / :691-704) runs THROUGH them — which is what delivers
    # `ldn(mbkt)=MIN(rmxl_min+e3t(mbkt+1,Kmm), l_int(mbkt))` at each column's
    # own seafloor. Without the mask every dry row re-widens the ldown carry
    # and the bottom limitation never arrives.
    tke_dry_wmask: bool = False                  # True = NEMO wmask'd en
    # Coefficients read before tke_avn overwrites them. Generic/diagnostic
    # recipes retain the historical current-subiteration path; complete NEMO
    # cards explicitly select the carried restart/previous-step pair.
    tke_preclosure_coeff_source: str = "current_subiteration"
    tke_matrix_evaluation: str = "factored"
    tke_solver_evaluation: str = "shared_thomas"
    tke_etau_exponential_evaluation: str = "jax_expression"
    tke_htau_evaluation: str = "jax_expression"
    tke_mxl_raw_evaluation: str = "factored"
    tke_langmuir_evaluation: str = "vectorized"
    tke_shear_evaluation_stage: str = "implicit_solve_state"
    tke_shear_metric_source: str = "tpoint_jacobian"
    tke_n2_evaluation_stage: str = "implicit_solve_state"
    # T15 — bottom TKE BC: en(mbkt+1)=max(0.001875*CdU_bot*|u_bot|,rn_emin)
    # (zdftke.F90:279-288), reusing the shared nemo_effective_bottom_drag_r.
    # Deep/not entrainment-relevant (Phase-1 ranking) but implemented for
    # completeness. Requires a NEMO bottom_drag_scheme.
    tke_bottom_bc: bool = False                  # True = NEMO bottom BC
    # T21 — avm ceiling: NEMO's tke_avn has NO ceiling on avm at all (the
    # closure's own max(rn_ediff*zmxlm*sqrt(en), avmb) is unbounded above);
    # legoESM's kappaM_max defaults to K_conv (=100, numerically coincides
    # with the EVD replace-value rn_evd by default but is a SEPARATE knob —
    # the TKE closure's own ceiling could otherwise clip K_M before EVD ever
    # sees it). None (default, BIT-IDENTICAL) keeps kappaM_max=cfg.K_conv;
    # the kamm card sets this to float('inf') (no ceiling).
    tke_kappaM_max: float | None = None           # inf = NEMO (no ceiling)
    # T4 — Burchard now×before shear (zdfsh2.F90:44-92), extended #1226
    # sh2_walk.py Candidate E/F to the FULL face-native transcription
    # (zdfsh2.F90:78-94). Requires outer_integrator="leapfrog" (construction
    # raises otherwise); the FE kamm card keeps "squared_centered" (FE-frame
    # fidelity ceiling — no before-velocity state, same class as this
    # card's other FE-frame notes).
    tke_shear_production: str = "squared_centered"  # "nemo_face_native" = MLF-only
    # #1455 — avm INSIDE the zdfsh2 face sum (``p_avm(ji+1)+p_avm(ji)``,
    # zdfsh2.F90:80) rather than factored out and multiplied at the T-point.
    # Only meaningful with tke_shear_production="nemo_face_native" (dispatch
    # raises otherwise) ⇒ MLF-only. Default "tpoint" = BIT-IDENTICAL.
    tke_shear_avm_weighting: str = "tpoint"        # "nemo_face" = MLF-only
    # T8/T13 — rn2b (true leap-frog BEFORE/Nbb) for Prandtl zri + Langmuir PE.
    # Requires outer_integrator="leapfrog" (construction raises otherwise).
    tke_n2_time_level: str = "step_entry"          # "nemo_before" = MLF-only

    # ------------------------------------------------------------------
    # GM/Redi mesoscale eddy parameterization. Adaptive κ via Visbeck 1997
    # (default) or Treguier 1997 (gm_kappa_scheme="treguier", the NEMO
    # nn_aei_ijk_t=21 oracle scaling — supersedes the 2026-05-14 decision
    # to skip Tréguier, added 2026-07-02 after the GM-effectiveness diag).
    # ------------------------------------------------------------------
    use_gm_redi: bool = True
    # Adaptive-κ_GM scaling: "visbeck" (Visbeck 1997, the historical legoESM
    # DINO choice) | "treguier" (Treguier 1997 / NEMO nn_aei_ijk_t=21 — the
    # ACTUAL DINO+ORCA1 oracle scaling; cap aei0 = 0.5·rn_Ue·rn_Le
    # (ldftra.F90:332 — NEMO's explicit 1/2 factor) = 0.5·0.03·100 km
    # = 1500 m²/s from the DINO &namtra_eiv). The GM-effectiveness diagnostic
    # (2026-07-01) showed Visbeck κ (200-2000) under-predicts the 1° channel
    # need — Treguier is the faithful option. Lat-lon only (MPAS raises).
    gm_kappa_scheme: str = "visbeck"
    treguier_aei0: float = 1500.0  # Treguier κ cap [m²/s] = 0.5·rn_Ue·rn_Le (ldftra.F90:332)
    visbeck_alpha: float = 0.015   # Visbeck dimensionless prefactor
    visbeck_kappa_min: float = 200.0      # κ_GM floor [m²/s]
    visbeck_kappa_max: float = 2000.0     # κ_GM ceiling [m²/s]
    redi_S_max: float = 0.005             # Redi slope tapering threshold
    gm_redi_slope_scheme: str = "triads"  # Griffies 1998 triads (matches NEMO iso-neutral)
    # Lateral TRACER mixing direction: "geopotential" (legacy — iso-level
    # Laplacian K_h = ½·U_T·Δ) or "isoneutral" (NEMO ln_traldf_iso: Redi
    # iso-neutral Laplacian with kappa = ½·U_d·Δ(φ) row-scaled, slope cap
    # rn_slpmax via redi_S_max, EIV-independent — use_gm_redi stays the
    # EIV switch; K_h is zeroed to avoid double-counting; the vertical
    # diagonal K33 is solved IMPLICITLY = NEMO ln_traldf_msc).
    lateral_tracer_mixing: str = "geopotential"
    # Steep-slope handling for the isoneutral operator: "dm95_taper"
    # (legacy — kappa tapers to 0 at steep slopes) or "nemo_cap" (NEMO
    # ldfslp: slope capped at redi_S_max, taper 1 — keeps flattening
    # steep fronts; the oracle semantic).  Only read when
    # lateral_tracer_mixing="isoneutral".
    redi_slope_limit: str = "dm95_taper"
    # Mixed-layer-depth criterion for the NEMO ldfslp slope ramp / native
    # slopes (GMRediConfig.mld_criterion): "rho_c" (default, byte-identical
    # potential-density difference) or "n2_integral" (NEMO zdfmxl.F90:91-105
    # exact integral(MAX(N^2,0) dz) >= g*rho_c/rho0). The nemo_dino_kamm card
    # selects "n2_integral"; only affects runs with the ML ramp / native
    # slopes active. Dispatch raises on an unknown value.
    gm_redi_mld_criterion: str = "rho_c"
    # N^2 fed to the NEMO-native isopycnal slopes (GMRediConfig.slope_n2):
    # "adiabatic" (default, byte-identical parcel-displacement N^2) or
    # "nemo_bn2" (NEMO's rn2b, the linearised alpha/beta bn2 that ldfslp
    # actually consumes).  The two diverge with pressure, so "adiabatic" biases
    # the slopes progressively at depth; on the DINO y5 twin |wslpi| ran 1.48%
    # high below level 18, which "nemo_bn2" removes (-> 0.05%).  The
    # nemo_dino_kamm card selects "nemo_bn2".  Dispatch raises on an unknown
    # value.
    gm_redi_slope_n2: str = "adiabatic"
    gm_redi_slope_n2_evaluation: str = "recompute"
    # Native ldf_slp input construction.  Global defaults preserve the legacy
    # current-geometry density round trip; the two DINO NEMO cards select the
    # literal Nbb geometry + zn/rho0 construction below.
    gm_redi_slope_prd_geometry_stage: str = "current_step"
    gm_redi_slope_prd_evaluation: str = "density_roundtrip"
    # Native ldf_slp U/V metric arithmetic. The global division default is
    # byte-identical; the two NEMO cards select stored reciprocal + multiply.
    gm_redi_slope_metric_evaluation: str = "division"
    # ldfslp 7 km limiter face thickness: static legacy construction or the
    # NEMO QCO live e3u/e3v built from NOW SSH. Only the NEMO cards select live.
    gm_redi_slope_face_thickness_evaluation: str = "static_face"
    # traldf_iso zA11/zA22 face thickness. The generic default retains the
    # historical T-point Jacobian; the two NEMO cards consume live QCO faces.
    gm_redi_flux_face_thickness_evaluation: str = "tpoint_jacobian"
    # traldf_iso final T-point divisor. The generic default preserves the
    # reference/Jacobian thickness; the two NEMO cards select live e3t(Kmm)
    # independently of their horizontal face-thickness selection.
    gm_redi_divisor_thickness_evaluation: str = "reference_jacobian"
    # Static Redi coefficient arithmetic. Generic cards preserve the grouped
    # equatorial-kappa*cos(lat) path; the two NEMO cards use ldf_c2d literally.
    gm_redi_horizontal_evaluation: str = "cosine_scaled"
    # traldf_iso A31/A32 vertical-skew arithmetic. Generic cards retain the
    # historical normalized-sum topology; the two NEMO cards use source order.
    gm_redi_vertical_skew_evaluation: str = "normalized_sums"
    # traldf_iso A33 slope-square association. Generic cards retain the
    # exponent form; the two NEMO cards use the written left-associated form.
    gm_redi_a33_evaluation: str = "normalized_square"
    # W-position slope stage used by the Redi vertical flux. Generic cards
    # retain the original Redi tuple; the two NEMO cards carry the post-stage
    # pair already computed for the bolus path.
    gm_redi_w_slope_stage_evaluation: str = "redi_tuple"
    # ldfslp mixed-layer-ramp depth construction. Only the two DINO NEMO
    # cards select raw-mesh NOW-QCO depths and literal face accumulation.
    gm_redi_slope_depth_evaluation: str = "legacy_jacobian_t_surface"
    # Treguier ldf_eiv column-reduction topology. Global default retains the
    # historical tree reduction; the two NEMO cards use source-ordered left
    # accumulation.
    gm_treguier_vertical_reduction_evaluation: str = "tree"
    # Treguier zn sqrt forward rule. Global default preserves the historical
    # 1e-30 floor; the two DINO NEMO cards use exact SQRT(MAX(rn2b,0)).
    gm_treguier_sqrt_evaluation: str = "guarded_floor"
    # GM eddy-induced (bolus) advection FORM for gm_redi_slope_scheme=
    # "nemo_iso_lap" (GMRediConfig.gm_bolus_advection): "centred" (default, byte-
    # identical — 2nd-order centred bolus flux inside the iso operator) or
    # "through_fct" (NEMO traadv: the bolus transport is added to the advecting
    # mass flux so it passes through the monotone FCT limiter). The nemo_dino_kamm
    # card selects "through_fct"; only read with slope_scheme="nemo_iso_lap".
    gm_bolus_advection: str = "centred"
    # NEMO ldftra.F90:716-718 per-face kappa averaging for the bolus psi.
    # See GMRediConfig.gm_bolus_kappa_face_average; the kamm card sets True
    # (eiv-transport rel err median 3.4% -> 0.16% vs NEMO's dumped transport).
    gm_bolus_kappa_face_average: bool = False

    # ------------------------------------------------------------------
    # Lateral mixing of momentum (geopotential / iso-level Laplacian;
    # confirmed match with NEMO via Zenodo namelist 2026-05-14)
    # ------------------------------------------------------------------
    U_M: float = 0.27              # viscous velocity scale [m/s] (rn_Uv)
    # High-latitude / equatorial protection (MOM6 OM4 standard knobs).
    # Diagnosed empirically (2026-05-14) as the late-time stability fix:
    # without these, A_h(j)·cos(φ) drops to 34% at 70°N/S and the
    # equatorial waveguide goes unconstrained (f→0). Enabling them
    # turns a day-28 blowup into a 35-day-stable run with the
    # Hollingsworth correction.
    A_h_floor: float = 1000.0      # min effective A_h [m²/s] after cos(lat) scaling
    A_h_eq_boost: float = 3.0      # equatorial Laplacian-viscosity boost factor
    A_h_eq_sigma_deg: float = 5.0  # boost Gaussian half-width [deg]
    # Tracer iso-neutral diffusion velocity scale (R1 only; eq below
    # Table 2). At R1 our GM/Redi handles this — we keep U_T for
    # reference but do not apply a separate harmonic tracer diffusion.
    U_T: float = 0.027             # tracer diffusivity velocity scale [m/s] (rn_Ut)

    # ------------------------------------------------------------------
    # MPAS-only equatorial viscosity boost (grid-specific stabilizer).
    # The lat-lon path protects the equatorial waveguide with A_h_eq_boost
    # (above): where f→0 the Coriolis restoring vanishes and the forced
    # equatorial jet is numerically unconstrained. The MPAS implicit-CN
    # barotropic solver's Coriolis predictor-corrector has the SAME blind
    # spot — without protection the wind-driven equatorial jet runs away
    # (DIAGNOSED: |u| 1.8→7.6 m/s by day 20 → NaN by day 30; fastest edges
    # all at |lat|<3°; dt-independent, forcing-required, viscosity-of-the-
    # uniform-kind-insensitive → a dynamical f→0 mode, not grid noise).
    # MPASOceanConfig.equatorial_visc_boost applies the SAME tight-Gaussian
    # A_h·(1 + boost·exp(−½(lat/σ)²)) profile the lat-lon A_h_eq_boost uses
    # (σ=5° matches A_h_eq_sigma_deg). IGNORED on the lat-lon path. Boost
    # SWEEP: boost=3 NaNs day50; boost=5 stable but jet peaks 4.5 m/s; boost=8
    # peaks ~2.1 m/s — chosen default (≈9× A_h at the equator, MPAS 3–10 range).
    # SCOPE: this cures the EARLY equatorial mode (stable days 0–~90, was NaN
    # day 30). A SEPARATE instability (#3) limits the full year: the regional
    # Voronoi mesh has distorted (anisotropic dcEdge≪dvEdge) cells in the
    # southern re-entrant-channel / buffer transition (lat≈−67°) — see
    # _diag_dino_mpas_blowup.py — and as the ACC jet matures there (~day 100)
    # those cells go unstable (|u| regrows → NaN ~day 130), viscosity-
    # insensitive (boost 8/12, baro-u-visc 0/1e4/3e4 all NaN day 130). That is
    # a mesh-quality issue (the generator skips Lloyd, voronoi.py:1701), not a
    # config knob; full-year MPAS DINO needs a better southern-channel mesh.
    mpas_equatorial_visc_boost: float = 8.0   # low-lat A_h boost factor [-]

    # ------------------------------------------------------------------
    # Bottom drag (paper Sect 2.1 "nonlinear friction term"; namelist
    # rn_drag = 1e-3 quadratic).
    # ------------------------------------------------------------------
    C_d_bottom: float = 1.0e-3     # quadratic drag coefficient
    bottom_drag_bg_velocity: float = 0.1   # u_bg [m/s] for MOM6 quadratic-with-floor form
    bottom_drag_bbl_thickness: float = 50.0  # BBL thickness [m] for distributed drag
    # NEMO zdfdrg drag law: "legacy" keeps the historical MOM6 form above
    # (bit-exact); "nemo_quadratic" is the DINO reference's ACTUAL namdrg
    # selection (ln_non_lin: r = Cd0*sqrt(u^2+v^2+ke0) with Cd0 = C_d_bottom
    # and the namelist_ref ke0 = 2.5e-3 m^2/s^2); "nemo_loglayer" = the
    # zdfdrg np_loglayer option.  Threaded to the model config's
    # bottom_drag_scheme on BOTH the lat-lon and MPAS DINO paths.
    bottom_drag_scheme: str = "legacy"
    n_barotropic_substeps: int = 30   # baroclinic-to-barotropic step ratio

    # ------------------------------------------------------------------
    # Time stepping
    # ------------------------------------------------------------------
    dt: float = 2700.0             # baroclinic timestep [s] (45 min, Table 2)

    # ------------------------------------------------------------------
    # Numerical scheme selections (decisions log 2026-05-14):
    # - PGF: adcroft (legacy default).  NOTE (#1226): "adcroft" on the
    #   masked-zco staircase is the eta=0 along-level gradient ONLY — it
    #   misses NEMO hpg_sco's qco (1+r3t) stretch and gdept_z0 slope term
    #   (zuap), i.e. the discrete topographic form stress at steps (wall-
    #   face pgf sign flip vs NEMO).  The NEMO-faithful cards select
    #   pgf_scheme="nemo_sco" (+ pgf_quadrature="nemo_trapezoid").
    # - Barotropic solver: implicit_cn (avoid checkerboard noise)
    # - Tracer advection: tvd (start simple; sensitivity study deferred)
    # - hi_precision_pressure: True
    # - Free-slip lateral BC: legoESM default (matches NEMO)
    # - Vector-invariant + AL81 EEN PV-flux: legoESM default
    # ------------------------------------------------------------------
    pgf_scheme: str = "adcroft"
    # Vertical p' quadrature (LatLonCGridOceanConfig.pgf_quadrature):
    # "trapezoid" (conserves energy), "cell_integral" or "nemo_trapezoid" (dynhpg recurrence —
    # the DINO oracle; on DINO's stretched levels the two differ).
    pgf_quadrature: str = "trapezoid"
    # Vertical coordinate for the lat-lon path: "zstar" (legacy — all 36
    # levels compressed to the local bowl depth, terrain-following) or
    # "masked_zco" (NEMO DINO_R1 ln_zco: FLAT geopotential levels with
    # full-cell bottom masking per zgr_msk_top_bot — wet iff
    # gdept(k) < H; the column's depth snaps to the interface below the
    # deepest wet centre).  The oracle runs masked z-levels, so the
    # r1_exact preset selects "masked_zco".  MPAS keeps its own column
    # handling and rejects "masked_zco".
    vertical_coordinate: str = "zstar"
    barotropic_solver: str = "implicit_cn"
    barotropic_implicit_theta_eta: float = 0.55
    # When barotropic_solver="rigid_lid", DINO applies the FULL Veros-faithful
    # ACC stack (ab2 outer + explicit_ab2 Coriolis + ab2_scope="advective" +
    # this dt_mom ratio); a BARE rigid_lid flip runs away because the bottom-drag
    # depth-mean only reaches the streamfunction barotropic balance via the
    # du_diss fold, which is gated on ab2_scope="advective" (veros_acc_recipe.py).
    # dt_mom = dt / ratio under-relaxes momentum to accelerate the ACC spin-up
    # (Veros dt_mom=4800/dt_tracer=43200 ⇒ 9). Ignored unless rigid_lid.
    rigid_lid_dt_mom_ratio: float = 9.0
    # Barotropic averaging filter (explicit_substep only): "cosine"
    # (legacy) | "power_law" | "box" | "nemo_boxcar_centred" (dynspg_ts
    # ln_bt_fw=F + nn_bt_flt=2 — the DINO namelist selection).
    barotropic_time_filter: str = "cosine"
    # NEMO namdyn_spg rn_bt_alpha.  The NEMO DINO cards state the deck's 0.0
    # explicitly even though nn_bt_flt=2 takes the hard-coded coefficient arm.
    # None is an unset sentinel, never a physical fallback.
    nemo_barotropic_filter_alpha: float | None = None
    # In-substep barotropic Coriolis (node 16): "avg" (legacy 4-pt average,
    # which annihilates the 2Δx checkerboard -> spurious deep-equatorial jet)
    # | "een" (NEMO dyn_spg_ts::dyn_cor_2D enstrophy-conserving EEN
    # ln_dynvor_een, which restores the null mode).  DINO uses ln_dynvor_een.
    barotropic_coriolis: str = "avg"
    # Barotropic-Coriolis split (node 16 LIVE application): "frozen" (default)
    # keeps the planetary Coriolis frozen in F_slow across the substep window;
    # "live" removes the pre-step 2D barotropic Coriolis from F_slow and applies
    # it LIVE each substep on the evolving transport (NEMO dyn_spg_ts:296-300 +
    # dyn_cor_2D). Under vorticity_scheme="een_total" the "live" split REQUIRES
    # barotropic_coriolis="een" so the subtraction/live stencils cancel — this
    # is what unblocks the leapfrog (nemo_dino_kamm_mlf) at dt=2700 by
    # continuously restoring the 2Δx C-grid rotational null mode the frozen form
    # leaves undamped under the leapfrog's neutral stability.
    barotropic_coriolis_split: str = "frozen"
    # ln_bt_auto: compute n_barotropic_substeps from the external-wave
    # CFL with this Courant ceiling (rn_bt_cmax); <= 0 disables (use
    # n_barotropic_substeps as-is).
    barotropic_auto_cmax: float = 0.0
    # LatLonCGridOceanConfig.barotropic.barotropic_diffusion_alpha (#1226),
    # threaded 1:1 via from_flat/BarotropicConfig. NEMO has no eta-diffusion
    # term in dynspg_ts; the legoESM default 0.01 is a forward-frame 2Δx
    # stability crutch. Default here (0.01) keeps every non-kamm recipe
    # bit-identical; the kamm cards override to 0.0 (see DINO_RECIPES).
    barotropic_diffusion_alpha: float = 0.01
    # LatLonCGridOceanConfig.barotropic.barotropic_face_depth (#1226), threaded
    # 1:1 via from_flat/BarotropicConfig.  "min_rule" (default, bit-identical
    # legacy) | "nemo_ssh_avg" (NEMO dynspg_ts.F90 zhup2_e/zhvp2_e ssh-average
    # face depths).  The kamm cards override to "nemo_ssh_avg" (zero-deviation
    # track item 2 — see the card comment in DINO_RECIPES).
    barotropic_face_depth: str = "min_rule"
    # ``generic`` (legacy shared FV association) | ``nemo_literal`` (active
    # dynspg_ts source association). NEMO-fidelity cards select the latter.
    barotropic_continuity_evaluation: str = "generic"
    # ``generic`` keeps pre-normalised SM2005 weights on the cancelled H*U
    # transport. ``nemo_literal`` preserves raw wgtbtp2, metric transport,
    # reciprocal metric, and one final r1_wgt2s division (dynspg_ts.F90:
    # 734-737,999-1000). NEMO-fidelity cards select the latter.
    barotropic_transport_accumulation_evaluation: str = "generic"
    # ``generic`` preserves the shared fused vertical reduction. The two
    # NEMO-fidelity cards select ``nemo_literal``: BEFORE/Kbb live face
    # thickness with source-ordered vertical accumulation (istate.F90:149-155).
    barotropic_seed_evaluation: str = "generic"
    # ``generic`` preserves the shared AL81 coefficient association.
    # ``nemo_literal`` preserves dynspg_ts.F90:1517-1565 source ordering.
    barotropic_een_coefficient_evaluation: str = "generic"
    barotropic_pgf_evaluation: str = "generic"
    # LatLonCGridOceanConfig.barotropic.barotropic_seed_face_depth (#1226
    # round 2 item 1), threaded 1:1 via from_flat/BarotropicConfig.
    # "min_rule" (default, bit-identical legacy) | "nemo_ssh_avg" (the
    # barotropic substep loop's ENTRY seed uses the same NEMO ssh-average
    # face depth as barotropic_face_depth — the lego stand-in for how
    # NEMO's persistent un_e/vn_e = puu_b/pvv_b(Kbb) is itself finalized,
    # dynspg_ts.F90:963-966,978-979).  The kamm cards override to
    # "nemo_ssh_avg" (see the card comment in DINO_RECIPES).
    barotropic_seed_face_depth: str = "min_rule"
    # BarotropicConfig.nemo_prognostic_barotropic_state, threaded 1:1 via
    # from_flat.  False (DEFAULT, main's behaviour): no prognostic external
    # mode is allocated in the initial state and the barotropic window seeds
    # from the 3-D reduction.  True: the state carries NEMO's uu_b/vv_b pair
    # (oce.F90:39,99) and the window reads it (dynspg_ts.F90:484-500).  Only
    # the NEMO DINO cards select it; every other DINO recipe carries no new
    # prognostic state.
    nemo_prognostic_barotropic_state: bool = False
    tracer_advection: str = "tvd"
    # Hollingsworth correction for KE gradient (fixes Hollingsworth-
    # Kallberg instability over stratified bathymetry; legoESM #263).
    # Matches NEMO's nn_dynkeg=1 default.
    ke_gradient_scheme: str = "hollingsworth"
    # Lateral momentum viscosity OPERATOR (node 14). "vector_laplacian" (default)
    # applies a single A_h·cos(φ) scalar OUTSIDE the vector Laplacian;
    # "nemo_div_curl" embeds NEMO's ahmt(T)/ahmf(F) = ½·rn_Uv·MAX(e1,e2)
    # coefficient INSIDE the div/curl (NEMO dyn_ldf_lev_lap). On the DINO
    # Mercator grid (e1≈e2) the magnitude matches A_h·cos(φ) to O(Δλ²) (~2e-5
    # worst-case, machine-level only at the equator); the difference is the
    # coefficient-gradient placement cross-terms.
    lateral_viscosity_operator: str = "vector_laplacian"
    # #1455: e3-weighting of the "nemo_div_curl" div/curl (only meaningful
    # paired with lateral_viscosity_operator="nemo_div_curl"; construction
    # raises otherwise). "off" (default, bit-identical) keeps the documented
    # horizontal-metrics-only simplification; "nemo_e3" restores NEMO's
    # e3u/e3v/e3f weighting (dynldf_lev_rot_scheme.h90:22-29,41,51). A
    # faithful transcription (verified against NEMO 5.0.2 source), but a
    # controlled A/B on the RUN_GDB restart measured it WORSENING the
    # dyn_ldf gate rows, not closing them -- so the kamm card leaves this
    # at the default "off" (see the card comment near
    # "lateral_viscosity_operator": "nemo_div_curl" for the measurement).
    # See LatLonCGridOceanConfig.lateral_viscosity_e3_weighting /
    # nemo_ldf_lap_viscosity_e3_cgrid.
    lateral_viscosity_e3_weighting: str = "off"
    # hi_precision_pressure is intentionally NOT a DINOConfig field —
    # the lat-lon dycore already pins it True at ocean_pe_latlon_cgrid.py
    # so a field on this config would never be read.

    # ------------------------------------------------------------------
    # Momentum / Coriolis / time-integrator scheme identity (the L2
    # intercomparison axes — see DINO_RECIPES). Defaults reproduce the legoESM
    # DINO stack (the NEMO double-gyre approximation: vector-invariant EEN
    # momentum, Matsuno-split Coriolis, forward-Euler outer integrator, total AB2
    # scope). The MITgcm / Oceananigans / Veros recipes override these to select
    # each model's canonical blocks (flux-form / WENO momentum, explicit-AB2
    # Coriolis, AB2 outer). Consumed by ``dino_lat_lon_model_config`` (lat-lon
    # C-grid path); the MPAS path keeps its own vector-invariant identity, so the
    # L2 recipes are lat-lon (matching the paper R1 comparison grid).
    # ``barotropic_solver="rigid_lid"`` ALWAYS forces the coordinated
    # Veros-faithful ab2 stack (it is the only barotropic path whose Coriolis is
    # AB2-consistent — see ``rigid_lid_dt_mom_ratio``), overriding these last.
    momentum_advection: str = "vector_invariant"  # "flux_form" (MITgcm) | "weno7" (Oceananigans)
    momentum_flux_scheme: str = "upwind"          # "centered" (MITgcm flux-form advScheme=2)
    # Vertical momentum advection (ZAD half of NEMO dyn_adv).  #1226
    # stage-chain audit root cause: legoESM's other options
    # ("upwind_perturbation" until 2026-12, "centered_full") compute the FLUX form
    # d(w*u)/dz, but NEMO dynzad.F90 discretizes the ADVECTIVE form w*du/dz
    # (NEMO's own comment: "w dz(u) = 1/(e1e2u*e3u)*mk+1[mi(e1e2t*ww)*dk(u)]").
    # The two forms differ by u*dw/dz at EVERY interior level -- measured as
    # the WHOLE ZAD mismatch (predicted-vs-observed residual corr -0.9992,
    # ratio 0.998; ZAD corr was 0.62/0.35, |x| 2.6/3.3 before the fix).  The
    # kamm card selects "nemo_advective" (the new transcription of
    # dynzad.F90:86-118, area-weighted w interpolation at both u- and v-face).
    vertical_momentum_scheme: str = "upwind_perturbation"
    # #1226 level-29-onset fix (zad_level29_onset_walk.py, commit b6d0d9877):
    # ONLY consumed when vertical_momentum_scheme="nemo_advective". NEMO's
    # dynzad.F90:86-119 has NO per-face umask/vmask guard inside its loop --
    # masking is deferred entirely to dynzdf.F90:121's post-hoc
    # ``* umask(ji,jj,jk)`` on the velocity update. legoESM's default
    # "min_rule" instead zeroes the flux G at any interface bordering an
    # inactive NEIGHBOUR cell, which incorrectly discards a straddling
    # u-/v-face's still-wet deeper T-neighbour's genuine ww -- explained
    # ~100% of the active-only dyn_zad row error at levels 29-34 (ratio
    # 1.000, zero free parameters). The kamm card selects "nemo_faithful"
    # (see VALID_ZAD_BOTTOM_FACE_MASK, legoesm.ocean.vertical).
    zad_bottom_face_mask: str = "min_rule"
    # Coupled NEMO QCO ww + live Kmm face-thickness path for dynzad.
    # Literal default keeps every non-DINO-fidelity recipe byte-identical.
    zad_qco_evaluation: str = "generic"
    # Which NEMO program's after-SSH slot the first wzv call reads; stated
    # per card, never inferred (decision 75).  Empty on a card that resolves
    # the nemo_literal ZAD branch is a hard error at step time.
    nemo_first_wzv_after_ssh: str = ""
    # Coupled post-barotropic WZV call-2 hdiv x Kaa-r3t evaluation.
    wzv_call2_evaluation: str = "generic"
    coriolis_scheme: str = "matsuno_split"        # "explicit_ab2" (MITgcm/Oceananigans/Veros)
    outer_integrator: str = "forward_euler"       # "ab2" | "leapfrog" (NEMO stp_MLF)
    # Vector-invariant vorticity flux scheme (relative + optionally planetary).
    #   "al81" (default) — relative-vorticity EEN triad; planetary Coriolis in the
    #     separate matsuno_split / explicit_ab2 face-f path.
    #   "een_total" — NEMO ln_dynvor_een: the ABSOLUTE vorticity (f+zeta)/e3f rides
    #     the SAME EEN triad (Coriolis IN the RHS), the faithful DINO form. Pairs
    #     with coriolis_scheme="explicit_ab2" (Matsuno off) — used by the leapfrog
    #     (nemo_dino_kamm_mlf) card.
    vorticity_scheme: str = "al81"
    # Boundary-q for the AL81/EEN PV flux: "neumann_fill" (legacy smooth fill)
    # or "nemo_live" (vor_een ln_dynvor_msk=F: coast shear-zeta live in triads).
    een_q_boundary: str = "neumann_fill"
    # F-point vertex thickness (e3f) rule for the AL81/EEN PV flux: "min"
    # (default, MITgcm hFacZ convention) or "nemo_avg" (NEMO nn_e3f_typ=1,
    # dynvor.F90::vor_een masked average — #1226 item 10).
    een_e3f_scheme: str = "min"
    # "off" (default, bit-identical) or "nemo" (dyn_vor's e1v/e1u and e2u/e2v
    # weighting on the EEN transport, dynvor.F90:791-792 and :804-806).
    een_metric_weighting: str = "off"
    # Robert-Asselin filter coefficient (rn_atfp) for outer_integrator="leapfrog"
    # (NEMO plain RA, not Williams). NEMO default 0.1. Ignored otherwise.
    asselin_gamma: float = 0.1
    # Leap-frog tracer combine: "concentration" (legoESM before #3489) or the default
    # "thickness_weighted" (NEMO trazdf.F90:271-278 — conserves tracer CONTENT
    # under the moving z-star coordinate). See LatLonCGridOceanConfig.
    tracer_combine: str = "thickness_weighted"
    # Global eta-volume projection (legoESM stabilizer). NEMO has no analogue --
    # ssh_nxt is conservative by construction -- and the projection's uniform
    # shift breaks flux-form constancy preservation, so the oracle cards set it
    # False. Default True preserves existing legoESM behaviour.
    fix_eta_drift: bool = True
    ab2_scope: str = "total"                       # "advective" (Veros; forced by rigid_lid)
    # AB2 time-centering of the barotropic slow forcing F_slow (Oceananigans
    # Gᵁ convention).  REQUIRED whenever coriolis_scheme="explicit_ab2" pairs
    # with barotropic_solver="implicit_cn": the CN predictor gates its own FB
    # Coriolis off (_cori_fac=0) and the outer AB2 deliberately excludes the
    # barotropic increment from extrapolation, so without this flag the
    # barotropic-mode Coriolis is integrated FORWARD EULER at weight 1.0 —
    # unconditionally unstable, |G|=sqrt(1+(f·dt)²) per step (e-fold ≈ 2/(f²·dt):
    # ~6 d at 15° for dt=2700 s).  Diagnosed as the DINO 'oceananigans'-card
    # barotropic blowup (dino_l2_bisect o_ctl: basin-scale off-equatorial eta
    # quadrupole, |eta| 6 m by day 15, growth rate ∝ dt).  The validated-stable
    # Silvestri §5 jet runs the same Coriolis routing WITH this flag on.
    barotropic_slow_forcing_ab2: bool = False     # True (Oceananigans card)

    # ------------------------------------------------------------------
    # Derived / effective properties
    # ------------------------------------------------------------------

    @property
    def A_v_bg_effective(self) -> float:
        """Effective background vertical VISCOSITY [m²/s] for the momentum
        solve (the model ``A_v`` and the TKE ``kappaM_min``).

        For ``vmix_scheme="tke"`` this is ``max(A_v_bg, tke_momentum_visc_bg)``
        — a FLOOR that damps the diagnosed SW channel-corner surface-momentum
        instability (a higher A_v_bg override still wins).  ``kpp``/``constant``
        keep ``A_v_bg`` (they are stable at the paper 1.2e-4).  The tracer
        background ``K_v_bg`` is NOT raised here, so the thermocline mixing
        stays at the paper value.
        """
        if self.vmix_scheme == "tke":
            return max(self.A_v_bg, self.tke_momentum_visc_bg)
        return self.A_v_bg


def dino_r1_exact_config(**overrides) -> DINOConfig:
    """DINO_R1 EXACTNESS preset (Level-1 campaign, step 1).

    Flips every DINOConfig selection whose EXACT NEMO block already exists
    onto the DINO_R1 oracle choice (tests/DINO_R1/EXP00/namelist_cfg — see
    docs/ocean/fidelity/dino_l1_exactness_audit.md):

    * ``eos="nemo_seos"``            — S-EOS, DINO coefficients (nameos)
    * ``vmix_scheme="tke"``          — the oracle closure (namzdf); NOTE the
      known multi-year SW-corner TKE instability (~d226 with the paper
      backgrounds) is accepted here: exactness first, the harness measures
      what the oracle-faithful configuration actually does
    * ``tke_momentum_visc_bg=A_v_bg``— stabilizer floor OFF (oracle
      avm0 = 1.2e-4 exactly; the 5e-4 floor is a legoESM stabilizer)
    * ``bottom_drag_scheme="nemo_quadratic"`` — zdfdrg ln_non_lin (#738)
    * ``use_gm_redi=False``          — ln_ldfeiv = .false. (NO eddy-induced
      velocity at R1)
    * ``lateral_tracer_mixing="isoneutral"``, ``redi_S_max=0.01`` —
      ln_traldf_iso Redi-only Laplacian (kappa = ½·U_d·Δ(φ) row-scaled,
      K_h zeroed) with the vertical diagonal K33 solved implicitly
      (= ln_traldf_msc).  Remaining deviation: NEMO CAPS the slope at
      rn_slpmax + ML ramp; we DM95-taper kappa around S_max
    * ``A_h_floor=0``, ``A_h_eq_boost=1`` — legoESM stabilizers OFF (the
      oracle viscosity is exactly ahm = Uv·Δ/2, no floor, no boost)
    * ``tracer_advection="fct2"`` — NEMO traadv_fct with nn_fct_h =
      nn_fct_v = 2 (2nd-order centred high flux + Zalesak), the oracle
      selection

    The preset also enables the oracle's seasonal forcing
    (``forcing_annual_cycle=True`` — ln_ann_cyc) and routes the wind
    through model.step (``wind_through_step=True`` — the TKE closure
    receives NEMO's taum incl. the x1.3 westerly boost).

    Fields that REMAIN approximate after this preset (later ladder steps,
    tracked in the audit doc):
    centred split-explicit barotropic (implicit_cn here), iso-neutral+MSC
    lateral diffusion, and the MLF leapfrog integrator.

    ``**overrides`` are applied on top (dataclasses.replace semantics).
    """
    import dataclasses as _dc

    base = DINOConfig(
        eos="nemo_seos",
        vmix_scheme="tke",
        bottom_drag_scheme="nemo_quadratic",
        use_gm_redi=False,
        A_h_floor=0.0,
        A_h_eq_boost=1.0,
        tracer_advection="fct2",
        vertical_coordinate="masked_zco",
        pgf_quadrature="nemo_trapezoid",
        # dynhpg ln_hpg_sco transcription (qco stretch + zuap slope term):
        # the discrete topographic form stress at staircase faces (#1226).
        pgf_scheme="nemo_sco",
        lateral_tracer_mixing="isoneutral",
        # #1226: the NEMO ln_traldf_iso operator IS nemo_iso_lap — the
        # DINOConfig default ("triads", the Griffies approximation) left this
        # NEMO-exactness preset running a non-NEMO explicit operator while
        # the isoneutral builder's slope_positions="nemo_native" routed the
        # implicit K33 through the a33 stencil: a mismatched split pair the
        # fn-entry MSC guard now rejects loudly.
        gm_redi_slope_scheme="nemo_iso_lap",
        redi_S_max=0.01,               # rn_slpmax
        redi_slope_limit="nemo_cap",   # ldfslp cap semantics (not DM95)
        # Centred split-explicit barotropic (ln_bt_fw=F + flt=1) is
        # INSEPARABLE from the MLF integrator: the window needs the
        # before-state (t-dt) start. The forward-frame reduction grows
        # energy from day ~30 and NaNs by d180 (job 8826132) — and
        # NEMO's own DINO namelist says the same ("model crashes if
        # ln_bt_fw=T"). The filter + ln_bt_auto blocks are shipped and
        # F90-locked; the PRESET keeps implicit_cn until ladder step 4
        # (MLF) wires the before-state start.
        forcing_annual_cycle=True,
        wind_through_step=True,
        surface_flux_divisor="nemo_live",   # trasbc.F90:152-153 live e3t (#1226)
    )
    # Stabilizer floor off: the oracle background viscosity is avm0 exactly.
    base = _dc.replace(base, tke_momentum_visc_bg=base.A_v_bg)
    if overrides:
        base = _dc.replace(base, **overrides)
    return base


# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# L2 model recipes (docs/next_implementations "DINO two-level recipe" campaign).
#
# A DINO recipe is a PURE CONFIG overlay on ``DINOConfig`` that selects the
# canonical legoESM blocks reproducing another ocean model's DINO numerics —
# NEVER a bespoke solver (oracle-recipe doctrine, CLAUDE.md / docs/ocean/
# fidelity/oracle_recipe_strategy.md). Each dict below is splatted onto a base
# ``DINOConfig`` via :func:`dino_config_for_recipe`; the model-identity block
# choices (momentum / Coriolis / integrator / barotropic solver) mirror the
# verified dycore bundles in ``legoesm.ocean.recipes`` (``mitgcm_v1`` /
# ``oceananigans_v1`` / ``veros_faithful_v1``) so they cannot drift, while EOS +
# vertical mixing + tracer advection are set to each model's DINO choice (the
# thermocline-relevant axes). L1 = the paper/NEMO cards; L2 = the three
# cross-model cards. All are lat-lon (the paper R1 comparison grid); the MPAS
# path keeps its own identity.
#
# EOS/vmix fidelity notes (mapped, some approximate — see the report):
#   * MITgcm EOS: ``unesco80`` ≈ MITgcm JMD95Z (Jackett & McDougall 1995) within
#     ~1e-3 kg/m^3; MITgcm's default MDJWF (McDougall 2003) is NOT bit-exact in
#     legoESM (a documented gap, not stubbed here).
#   * Oceananigans EOS: ``veros_gsw`` IS the TEOS-10 48-term polynomial
#     (SeawaterPolynomials.TEOS10) — exact family match.
#   * Oceananigans vmix ``catke``: Oceananigans' CATKEVerticalDiffusivity; it is
#     prognostic (the lat-lon model carries its TKE state like ``tke``). Its 1°
#     DINO multi-year stability is UNVERIFIED — smoke-gate before a long run;
#     ``richardson`` (≈ RiBasedVerticalDiffusivity) is the diagnostic fallback.
#   * Veros vmix ``tke`` is only stable to ~day 226 on our 1° DINO (the SW-corner
#     mode documented on ``DINOConfig.vmix_scheme``), so the Veros card is a
#     sub-annual comparison; MITgcm (``kpp``) and the L1 cards run to a year.
# ---------------------------------------------------------------------

DINO_RECIPES: dict[str, dict] = {
    # --- L1 — the identity card: legoESM production default (Wright + KPP). ---
    # Equivalent to a bare DINOConfig(); named for uniform selection.
    "legoesm_default": {
        "eos": "wright",
        "vmix_scheme": "kpp",
    },
    # --- L1 — the paper/NEMO-faithful card (Kamm et al. 2025). ---
    "nemo_paper": {
        "eos": "nemo_seos",            # Roquet 2015 S-EOS, DINO coefficients (paper)
        "eos_depth": "geometric",      # NEMO gdept (tendency-certificate: Δrhd 1.5e-5 vs 1.4e-4)
        "vmix_scheme": "tke",          # NEMO TKE (Blanke & Delecluse 1993)
        "tracer_advection": "tvd",     # NEMO FCT/TVD family (R1)
        "gm_redi_slope_scheme": "triads",   # Griffies iso-neutral triads (NEMO)
        "ke_gradient_scheme": "hollingsworth",  # NEMO nn_dynkeg=1
        "barotropic_solver": "implicit_cn",
        # NEMO zdfevd: hard rn2<0 switch on the adiabatic (eosbn2) N^2. The
        # smooth-sigmoid default leaks mixing into stable water and over-cools
        # the thermocline by ~0.7 C (see DINOConfig.convection_smooth_transition).
        "convection_smooth_transition": False,
        "convection_n2_mode": "adiabatic",
        "convection_n2_threshold": -1e-12,   # NEMO zdfevd rn_evd threshold
    },
    # === COMPLETE NEMO-DINO card (Kamm et al. 2025) — EVERY setting explicit and
    # === cited to our NEMO 5.0.2 cfgs/DINO namelist_cfg/_ref, so nothing silently
    # === inherits a legoESM default. Unlike "nemo_paper" (a partial overlay that
    # === falls back to non-NEMO defaults on ~8 fields), this is the audited full
    # === match. See docs/ocean/fidelity/dino_setup_audit.md + the setup+namelist
    # === audit. ONE piece is not yet config-matchable and is flagged TODO below
    # === (Madec ln_traldf_iso + ln_ldfeiv). Grid: pair with nemo_faithful_dino_config
    # === for NEMO's exact 52x199 mesh + bathymetry frame.
    "nemo_dino_kamm": {
        # -- EOS (nameos: ln_seos=T, rn_lambda1=0.06, rn_mu1=1.497e-4) --
        "eos": "nemo_seos",
        "eos_depth": "geometric",                # key_qco z*/gdept depth for S-EOS
        # -- Vertical coordinate (namusr_def: ln_zco_nam=T, ln_zps_nam=F -> full-step z) --
        "vertical_coordinate": "masked_zco",
        # -- Hydrostatic PGF (namdyn_hpg: ln_hpg_sco=T — forced by qco/nonlinear
        #    free surface even on z-levels; dynhpg.F90:181 rejects hpg_zco).
        #    "nemo_sco" = the hpg_sco transcription: qco (1+r3t) thickness
        #    stretch + the gdept_z0 slope-correction term (zuap) — the terms
        #    that transmit the discrete topographic form stress at staircase
        #    u-faces (#1226 wall-face sign flip).  Paired with the dynhpg
        #    trapezoid p' quadrature on the exact gdept ladder (enforced). --
        "pgf_scheme": "nemo_sco",
        "pgf_quadrature": "nemo_trapezoid",
        # -- Vertical mixing (namzdf: ln_zdftke=T; namzdf_tke rn_ediff=0.1 rn_ediss=0.7) --
        # FE-FRAME FIDELITY CEILING (Phase-2 #1317 T4/T8/T13): this card has
        # no carried leap-frog before-state, so TKEConfig.tke_shear_production
        # stays "squared_centered" (not the Burchard now×before cross term)
        # and TKEConfig.tke_n2_time_level stays "step_entry" (rn2b consumers
        # — Prandtl zri, Langmuir PE — reuse rn2 rather than the true Nbb
        # level). Both are MLF-only fixes; see nemo_dino_kamm_mlf, which
        # inherits this block and overrides ONLY those two axes.
        "vmix_scheme": "tke",
        "tke_momentum_visc_bg": 1.2e-4,          # rn_avm0 (NO legoESM 5e-4 stabilizer floor)
        "tke_prandtl_ri": True,                  # nn_pdl=1 Ri-dependent Prandtl (default namzdf_tke)
        # -- NEMO zdftke closure identity (namzdf_tke ref defaults; DINO sets no
        #    &namzdf_tke overrides). Flips the legoESM Mode-B/Veros TKE to the
        #    NEMO-faithful prognostic closure; cures the eq surface avm 32×
        #    over-mixing (mxl 16.8 m vs NEMO ~0.2 m). --
        "tke_prognostic": True,                  # NEMO prognostic en at model dt
        "tke_mxl_choice": 3,                     # nn_mxl=3 lup/ldown + ln_mxl0
        # ln_mxl0 overwrites rn_mxl0 with rmxl_min (zdftke.F90:859-862), and
        # DINO runs ln_zdfiwm=.FALSE. (namelist_ref:1200), so the anchor floor
        # is the DERIVED 1e-6/(rn_ediff*SQRT(rn_emin)) = 1e-2 m, not 0.04.
        "tke_nemo_derived_mxl_min": True,
        # ln_mxl0=.TRUE., so zdf_tke_init overwrites rn_mxl0 with rmxl_min
        # (zdftke.F90:859-862): the anchor floor IS the mixing-length floor.
        "tke_nemo_mxl0_rmxl_min_overwrite": True,
        "tke_nemo_mxl0_surface_tmask": True,
        "tke_n2_mode": "nemo_bn2",               # zdftke consumes eosbn2's rn2
        "tke_surface_bc": "nemo_dirichlet",      # en(1)=MAX(rn_emin0, rn_ebb·taum/rho0)
        "tke_dissipation": "nemo_1p5_split",     # zdftke zfact2/zfact3 1.5/0.5 split
        "tke_kappa_convention": "veros_sqrte",   # avm=rn_ediff·zmxlm·SQRT(en) (zdftke:713)
        "tke_alpha": 1.0,                        # en self-diffusion 0.5·(avm+avm) (zdftke:406)
        # -- Phase-2 #1317 Tier A: the ranked structural suspects (surface BC
        #    placement, background composition, buoyancy-sink discretization) --
        "tke_surface_bc_level": "nemo_z0",       # solve from jk=2, hold z=0 (#1 suspect)
        "vmix_background_mode": "nemo_max_floor",  # MAX-only floors, nothing added (#2 suspect)
        "tke_buoyancy_sink": "nemo_explicit",    # explicit -avt*rn2*dt, prev-step avt (#3 suspect)
        # -- Phase-2 #1317 Tier B: one-line card flips (knobs pre-existed) --
        "n2_before_advection": True,             # step-entry (Nnow) N² (stpmlf.F90:186-190)
        "convection_two_level_trigger": True,    # zdfevd MIN(rn2,rn2b) (zdfevd.F90:119)
        # -- Phase-2 #1317 Tier C: small faithful items (tke_prandtl_ri --
        #    already True above -> "nemo_ri" mode, see _dino_vertical_mixing_config) --
        # `en = MAX(en,rn_emin)*wmask` (MY_SRC/zdftke.F90:565 = upstream
        # :469) -> en==0 below the seafloor -> zmxlm==rmxl_min (:759 / :651)
        "tke_dry_wmask": True,
        "tke_bottom_bc": True,                   # en(mbkt+1) bottom-friction BC (zdftke:279-288)
        "tke_kappaM_max": float("inf"),          # T21: tke_avn has NO avm ceiling
        "tke_preclosure_coeff_source": "carried_previous_step",
        "tke_matrix_evaluation": "nemo_literal",
        "tke_solver_evaluation": "nemo_literal",
        "tke_etau_exponential_evaluation": "nemo_literal",
        "tke_htau_evaluation": "nemo_literal",
        "tke_mxl_raw_evaluation": "nemo_literal",
        "tke_langmuir_evaluation": "nemo_literal",
        "tke_shear_evaluation_stage": "step_entry",
        "tke_shear_metric_source": "nemo_qco_live_face",
        "tke_n2_evaluation_stage": "step_entry",
        "dino_wind_profile_evaluation": "nemo_literal",
        # -- Convection (namzdf: ln_zdfevd=T, rn_evd=100, nn_evdm=1; hard rn2<0 on eosbn2) --
        # NEMO's zdfevd trigger consumes rn2/rn2b from eosbn2 bn2 (eosbn2.F90:
        # 1459-1467): LOCAL alpha/beta evaluated at each cell's own gdept,
        # interpolated to the w-point by the geometric zrw weight, differenced
        # LINEARLY in T and S. Both arms are built on the Nnn geometry
        # (MY_SRC/stpmlf.F90:200-201) and consumed at zdfevd.F90:93 and :119.
        # We select that exact transcription: convection_n2_mode="nemo_bn2"
        # (enhanced_diffusion.py:147/161), matching tke_n2_mode above and
        # gm_redi_slope_n2 below, which already select it.
        #
        # RETRACTION (2026-08-18). This line previously selected "adiabatic"
        # (parcel displacement of both interface cells to the upper cell's
        # pressure, differenced through the full nonlinear in-situ density) on
        # the stated grounds that it is "numerically EQUIVALENT to the exact
        # bn2 (corr 1.0000, maxdiff ~9e-7 s^-2)". That justification is
        # REFUTED, and the metric that produced it could not have detected the
        # failure: the EVD trigger is not a magnitude comparison but a SIGN
        # TEST at rn2 < -1e-12, while the whole convective population sits at
        # |N^2| ~ 1e-10..1e-12 — five orders below the stratified interior that
        # sets the correlation. Measured on NEMO's own restart state, one step,
        # fp64, over all 322294 wet interior interfaces (trigger population
        # MIN(rn2,rn2b) <= -1e-12; window = interfaces 1..34, i.e. NEMO w-levels
        # 2..35 — the full-window count incl. interface 0 is 70389/70389/0/0):
        #     NEMO                          60845
        #     n2_mode="nemo_bn2"            60845   0 missed, 0 spurious
        #     n2_mode="adiabatic"           60797   48 MISSED, 0 spurious
        # Agreement is exact at EVERY threshold swept (-1e-10..0: NEMO 41874,
        # 67454, 70389, 70473, 70475 — nemo_bn2 identical at each; the parcel
        # form is not), i.e. the two fields agree in their ORDERING near zero,
        # not just on one cut. Directionality is state-dependent: at the
        # measured state 48 missed / 0 spurious; across the four following
        # trajectory states (kt 230401..230404, bn2 as reference) 32-43 missed
        # and 0-2 spurious. WHY they differ (settled by review, adversarial
        # decomposition at the spike): bn2's zrw weight puts alpha at
        # z = gdept_lo*(1-zrw) + gdept_up*zrw = gdepw, EXACTLY the interface;
        # the parcel form evaluates both parcels at the UPPER cell's depth —
        # off-centred by dz/2 from where N^2 lives, first-order there instead
        # of second. Swapping only that reference depth reproduces 47 of the
        # 48 misses (the T/S weight is a 13% effect, no flip; the Boussinesq
        # p/(rho0 g) depth reconstruction is 0.1%). At the spike — column
        # (j=158,i=42), interface 9 / NEMO w-level 10, the BEFORE (rn2b) arm —
        # the two disagree in SIGN on identical inputs: bn2 gives -4.066547e-09
        # (fires; reproduces NEMO's rn2b to every printed digit), the parcel
        # form gives +5.988313e-09 (does not fire). (The NOW arm at the same
        # cell is -7.19e-12 vs -7.52e-13 — a threshold crossing, not a sign
        # flip.) That one interface carried 99.995% of
        # the run's largest per-step tracer error: 5.710106e-02 K collapses to
        # -2.837890e-06 K when the exact N^2 is supplied, with the next five
        # largest errors bit-identical (a surgical fix, not a reshuffle).
        # Probe: scripts/validate/ocean_fidelity/dino_1226/evd_before_arm_n2.py
        # Acceptance test: tests/ocean/unit/test_evd_n2_mode_kamm_card.py
        # (card selection + a compensated-front column where the two modes
        # disagree in sign at the knife-edge).
        "convection_smooth_transition": False,
        "convection_n2_mode": "nemo_bn2",
        "convection_n2_threshold": -1e-12,
        # zdfevd.f90:107-110 REPLACES the assembled avt by rn_evd where the
        # trigger fires (zdfphy.f90:359 runs it AFTER the closure copy at
        # :348-351), and :121/:133-135 does the same to avm because DINO's
        # deck sets nn_evdm = 1.  Decision 94; there is no default.
        "convection_evd_composition": "nemo_replace",
        # -- Bottom drag (namdrg: ln_non_lin=T; namdrg_bot rn_Cd0=1e-3, rn_ke0=2.5e-3) --
        "bottom_drag_scheme": "nemo_quadratic",  # r = Cd0*sqrt(u^2+v^2+ke0)
        # -- dynzdf composition (#1226; namdrg ref default ln_drgimp=.true.,
        #    NOT overridden by cfgs/DINO/EXP00/namelist_cfg's &namdrg block).
        #    NEMO-faithful composition (namelist cites): ln_drgimp=T puts the
        #    bottom drag on the implicit vertical diagonal (dynzdf.F90:293-305,
        #    zdf_drag_in_matrix), removes the barotropic mean from the 3-D
        #    solve unconditionally (dynzdf.F90:147-171, zdf_baroclinic_only),
        #    and the barotropic mode gets its own explicit in-subcycle drag +
        #    pu_RHSi slow-forcing correction (dyn_drg, dynspg_ts.F90:700-706 +
        #    1584-1642, barotropic_drag_substep). The three together +
        #    explicit_substep is exactly the combination that lifts the
        #    drag_in_matrix+explicit_substep construction guard (baroclinic_only
        #    is required alongside barotropic_drag_substep — see
        #    ocean_model_latlon_cgrid.py's construction-time raises).
        #    Enablement here reflects FIDELITY (this is what NEMO's namelist
        #    actually runs), NOT a fix claim: the east-wall checkerboard
        #    v-mode status (previously measured inert across a 4-way
        #    zdf_drag_in_matrix x zdf_baroclinic_only attribution, 2026-07-23,
        #    before barotropic_drag_substep existed) is tracked separately on
        #    #1226. --
        "zdf_drag_in_matrix": True,
        "zdf_baroclinic_only": True,
        "zdf_implicit_solver_evaluation": "nemo_literal",
        "barotropic_drag_substep": True,
        # -- Tracer advection (namtra_adv: ln_traadv_fct=T, nn_fct_h=nn_fct_v=2) --
        "tracer_advection": "fct2",
        # -- Tracer lateral diffusion (namtra_ldf: ln_traldf_iso + ln_traldf_msc,
        #    nn_aht_ijk_t=20, rn_Ud=0.027, rn_Ld=100e3) + GM (namtra_eiv: ln_ldfeiv=T,
        #    nn_aei_ijk_t=21 => Treguier aei0 = ½·rn_Ue·rn_Le = 1500, NOT Ue·Le=3000
        #    — ldftra.F90:290 zUfac=r1_2·rn_Ud and :332 'aei0=1/2 rn_Ue*Le', the ½
        #    convention holds for BOTH aht0 and aei0; card fixed 2026-07-19). NEMO
        #    has NO separate geopotential background diffusion: its ONLY lateral
        #    tracer mixing is the isoneutral ½·Ud·max(e1,e2) ≈ 1501·cosφ. The
        #    prior card left lateral_tracer_mixing="geopotential" (K_h≈6e3
        #    horizontal — a Veronis mixer NEMO does not have) + kappa_Redi=200
        #    flat + dm95_taper: prime suspect for ACC 18-vs-69 Sv @y1 + the
        #    smoothness deficit (SSH small-scale 0.41x @y1). --
        # UNBLOCKED (2026-07-20, PR #1233): the 2026-07-19 runaway was NOT
        # missing-MSC — the explicit operator and implicit K33 used DIFFERENT
        # slope discretizations (PSD violated -> local antidiffusion). Fixed by
        # the shared-a33 construction (slope_positions="nemo_native", K33 =
        # traldf_iso_a33 verbatim, staircase masks). Faithful namtra_ldf
        # selections now live:
        "lateral_tracer_mixing": "isoneutral",   # ln_traldf_iso; no geopotential K_h
        "redi_slope_limit": "nemo_cap",          # ldfslp rn_slpmax cap (not DM95)
        "treguier_aei0": 1500.0,                 # 1/2*rn_Ue*rn_Le (ldftra.F90:332)
        #    NEMO's Madec STANDARD ln_traldf_iso operator + ln_ldfeiv GM bolus
        #    (ldf_eiv_trp_MLF), now implemented in the nemo_iso_lap path (conserving
        #    to machine precision + energetically correct — flattens isopycnals).
        "gm_redi_slope_scheme": "nemo_iso_lap",
        # namtra_adv ln_traadv_fct: NEMO adds the ln_ldfeiv GM bolus to the
        # advecting velocity, so the bolus flux goes THROUGH the monotone FCT
        # limiter (not a separate centred flux) — node 22 of the wiring diagram.
        "gm_bolus_advection": "through_fct",
        "gm_kappa_scheme": "treguier",
        # NEMO zdfmxl N^2-integral MLD criterion for the ldfslp slope ramp
        # (node 6/7); the pot-density default anchors the ML slope ramp at a
        # different depth (slopes corr 0.99 below ML, 0.33 inside).
        "gm_redi_mld_criterion": "n2_integral",
        # ldfslp consumes rn2b, not a parcel-displacement N^2 (eosbn2.F90:1455).
        # DINO y5: |wslpi| ratio 1.0121 -> 0.9989, deep (k>=18) 1.0148 -> 0.9995.
        "gm_redi_slope_n2": "nemo_bn2",
        "gm_redi_slope_n2_evaluation": "carried_step_entry",
        "gm_redi_slope_prd_geometry_stage": "before_step",
        "gm_redi_slope_prd_evaluation": "nemo_literal",
        "gm_redi_slope_metric_evaluation": "nemo_reciprocal",
        "gm_redi_slope_face_thickness_evaluation": "nemo_qco_live",
        "gm_redi_flux_face_thickness_evaluation": "nemo_qco_live",
        "gm_redi_divisor_thickness_evaluation": "nemo_qco_live",
        "gm_redi_horizontal_evaluation": "nemo_metric_literal",
        "gm_redi_vertical_skew_evaluation": "nemo_literal",
        "gm_redi_a33_evaluation": "nemo_literal",
        "gm_redi_w_slope_stage_evaluation": "nemo_post_slope_pair",
        "gm_redi_slope_depth_evaluation": "nemo_qco_live_literal",
        "gm_treguier_vertical_reduction_evaluation": "nemo_left",
        "gm_treguier_sqrt_evaluation": "nemo_forward_exact",
        "gm_bolus_kappa_face_average": True,
        # #1226 root cause: NEMO dynzad.F90 is the ADVECTIVE form w*du/dz,
        # not the FLUX form d(w*u)/dz that "centered_full" (and, until 2026-12,
        # the default "upwind_perturbation") computes -- the two differ by u*dw/dz at
        # every level, which was the whole dyn_zad mismatch (see the
        # DINOConfig.vertical_momentum_scheme comment above for the measured
        # numbers).  "nemo_advective" is the literal transcription of
        # dynzad.F90:86-118.
        "vertical_momentum_scheme": "nemo_advective",
        # #1226 level-29-onset fix (zad_level29_onset_walk.py, commit
        # b6d0d9877): dynzad.F90:86-119 has no per-face umask/vmask guard --
        # masking is deferred to dynzdf.F90:121's post-hoc *umask(jk).  The
        # default "min_rule" AND-of-neighbours mask incorrectly discards a
        # straddling face's still-wet deeper T-neighbour ww.  This IS the
        # NEMO-faithful transcription (dynzad.F90:86-119 vs vertical.py's
        # nemo_advective_vertical_momentum_advection) and stays the default
        # here regardless.  RETRACTED (#1455, re-localisation): "explained
        # ~100% of the active-only ZAD row error at levels 29-34" -- this is
        # NOT what re-running zad_level29_onset_walk.py's own STEP 5 shows;
        # the own-seafloor-u-face mechanism owns only 0.13% of the row's
        # total sum-of-squared-error, and the row's actual p99/max tail
        # concentrates at mid-column k=6-19, not the k=29-34 straddling
        # population. See fidelity_bar_gate.py PER_ELEMENT["dyn_adv ZAD"]
        # for the corrected localisation and current DEBT status.
        "zad_bottom_face_mask": "nemo_faithful",
        # Round 39: neither operand is independently faithful.  The call-1
        # Kaa-continuity ww + live e3u/e3v(Kmm) pair closes ZAD jointly while
        # thickness alone worsens it, so expose only the coupled selector.
        "zad_qco_evaluation": "nemo_literal",
        # Which program's after-SSH the FIRST wzv call reads.  Both
        # nemo_dino_kamm cards state the leapfrog's ssh_nxt continuity
        # prediction, which is what round 39 MEASURED on this card as the
        # pair that closes ZAD, and what these cards have always resolved to.
        # STATED, not inferred (decision 75).  See the VORTEX round-5 receipt
        # for the open item: the non-MLF card's own NEMO build has not been
        # re-read for which of the two it runs, so this records the measured
        # value rather than a re-derivation.
        "nemo_first_wzv_after_ssh": "leapfrog_continuity",
        "wzv_call2_evaluation": "nemo_literal",
        # NEMO's STANDARD gravity (phycst.F90:38) -- see NEMO_CONSTANTS_CONFIG.
        # 5.0e-5 from legoESM's canonical g; it was the whole remaining bn2
        # residual (N^2 median rel err 4.95e-05 -> 6.96e-06).
        "g": _NEMO_CONSTANTS.g,
        # NEMO's full-precision Earth rotation rate (phycst.F90:89, the
        # non-key_cice sidereal branch DINO takes) -- legoESM's canonical
        # constants.Omega is a 4-sig-fig ROUNDING of the same physical
        # constant (1.578e-5 relative). #1226: this was the entire ldf_eiv
        # kappa (aeiu) amplitude bias (ratio 1.000608 at corr=1.0), traced to
        # zRo = 0.4*zn/|f| (linear in 1/omega) then squared into zaeiw.
        "omega": _NEMO_CONSTANTS.Omega,
        # NEMO's exact seawater specific heat (eosbn2.F90:1899 rcp =
        # 3991.86795711963_wp; phycst.F90:118 notes rho0/rcp are defined in
        # eosbn2, not phycst) -- DINOConfig.c_p's paper-Table-1 default
        # (3991.86) TRUNCATES this at 6 sig figs (relative error 1.9933e-06).
        # #1226 tra_sbc_tem_piece_decompose.py: this truncation was the ENTIRE
        # tra_sbc tem residual (err_norm median 9.657e-07 -> 0.0 bit-identical
        # once NEMO's exact rcp is used); salinity has no rcp factor
        # (trasbc.F90:137) so it was already exact. Same NEMO_CONSTANTS_CONFIG
        # value already used by the Veros/OMIP-faithful paths
        # (constants_config.py:56, 67) -- reused here, not re-derived.
        "c_p": _NEMO_CONSTANTS.c_sw,
        # #1226: NEMO's usr_def_hgr.F90 DINO grid sets the T/u-face
        # meridional cell height EQUAL to the zonal width at every row
        # (pe1t = pe2t), a deliberate closed-form isotropic-Mercator
        # approximation -- NOT the true finite-difference R*dphi legoESM's
        # default "exact" convention computes. Closes the e2t (-1.27e-5..
        # +9.5e-6) / e1e2t (-2.5e-5..+4.1e-5) mesh_mask residual to ~1e-7
        # (roundoff) on the DINO R1 52x199 mesh. See
        # legoesm.grids.latlon.create_mercator_grid's docstring for the
        # NEMO citation. Since #1455 it ALSO puts the two v-face scale
        # factors on NEMO's own V-point Mercator latitude gphiv
        # (usrdef_hgr.F90:113/:118) instead of the mean of the two adjacent
        # tracer latitudes -- worth 3.3e-05 relative at the walls, and it
        # makes the F-point lateral-viscosity coefficient exact. The #516
        # transport contract is unchanged: the two end v-faces stay zero.
        "metric_convention": "nemo_isotropic",
        "vface_zonal_metric_evaluation": "nemo_vpoint",
        "redi_S_max": 0.01,                      # rn_slpmax (namtra_ldf ref default)
        # -- Momentum (namdyn_adv: ln_dynadv_vec + nn_dynkeg=1; namdyn_vor: ln_dynvor_een) --
        "ke_gradient_scheme": "hollingsworth",
        # -- Lateral momentum viscosity (namdyn_ldf: ln_dynldf_lap, nn_ahm_ijk_t=20,
        #    rn_Uv=0.27; NO boost/floor). Node 14: NEMO dyn_ldf_lev_lap embeds
        #    ahmt(T)/ahmf(F)=½·rn_Uv·MAX(e1,e2) inside div/curl. --
        "lateral_viscosity_operator": "nemo_div_curl",
        # #1455: e3-weighted div/curl variant EXISTS (lateral_viscosity_e3_
        # weighting="nemo_e3", nemo_ldf_lap_viscosity_e3_cgrid) as a faithful
        # transcription of dynldf_lev_rot_scheme.h90:22-29,41,51 -- but a
        # controlled A/B on the RUN_GDB restart (ww_inheritance_walk.py::
        # measure_dyn_ldf_corrected) measured it WORSENING both gate rows
        # (u |ratio-1| 1.86e-6->6.11e-6, v 7.24e-6->2.09e-5), not closing
        # them. NOT selected here (default "off", bit-identical) pending
        # further investigation (see DINOConfig.lateral_viscosity_e3_
        # weighting docstring and the dyn_ldf gate row notes).
        "A_h_eq_boost": 1.0,
        "A_h_floor": 0.0,
        # -- Barotropic / free surface (namdyn_spg: ln_dynspg_ts=T; nn_bt_flt=2; nn_e=30) --
        # FE-FRAME FIDELITY CEILING (verified 2026-07-18, step-dump twin vs NEMO
        # RUN_STEPDUMP kt=5760->5761): this card runs the barotropic mode on the
        # forward_euler outer frame, but NEMO-DINO's dyn_spg_ts is intrinsically
        # the MLF/centred barotropic (ln_bt_fw=F, a 2*nn_e window over 2dt seeded
        # from the before-level). Two MLF-only composition pieces are therefore
        # FAITHFULLY guarded OUT of this frame (do NOT re-wire them here):
        #   * barotropic_time_filter="nemo_boxcar_ab3" (AB3 vel + AM4 ssh temporal
        #     dissipation) requires outer_integrator="leapfrog" — the 2dt window +
        #     before-seed are what make the AM4 boxcar faithful; on the dt/nn_e
        #     forward window the dissipation window is halved (unfaithful).
        #   * barotropic_coriolis_split="live" (in-substep dyn_cor_2D) requires
        #     coriolis_scheme="explicit_ab2" so F_slow CONTAINS the planetary
        #     Coriolis for the pre-step subtraction to cancel; this card uses
        #     matsuno_split (planetary Coriolis applied as a separate rotation,
        #     NOT in F_slow) -> live subtraction would leave an O(1) residual.
        # The step-1 eta residual (interior rms 1.88e-2 m) is NOT a 2dx barotropic
        # checkerboard (2dx-proj/total = 0.000) but a smooth west-wall + equatorial
        # pattern = the forward_euler-vs-MLF integrator-frame difference, which no
        # barotropic sub-step composition can remove. The bit-faithful NEMO-DINO
        # dynspg_ts match is the MLF card (nemo_dino_kamm_mlf), not this FE card.
        # alpha=0: no NEMO counterpart; the 0.01 crutch masks pump signal
        # (2026-07-23 sweep B measured ~1/3 of the barotropic pump signal
        # masked by the default 0.01 eta-diffusion damping — it corrupts
        # oracle tendency comparisons). dynspg_ts.F90 has no eta-diffusion
        # term at all; set to 0 for the NEMO-true composition.
        "barotropic_diffusion_alpha": 0.0,
        # Zero-deviation track item 2 (#1226): NEMO's e1e2-weighted ssh-average
        # face depth for the substep flux AND drag/update depth (zhup2_e,
        # dynspg_ts.F90:568-592,658-666).  Pair-consistent with the tracer
        # continuity by construction: the substep loop builds the eta-update
        # divergence and the Hu_avg accumulation from the SAME gated flux
        # (mirroring NEMO's zhU -> ssh + un_adv, dynspg_ts.F90:604-643), and
        # the tracer step's Hallberg-Adcroft delta_U correction enforces
        # sum_k(h_u*u_corr) == Hu_avg for ANY face-depth mode (the lego
        # analogue of NEMO's barotropic-component replacement, :984-988).
        # Conservation gate: test_partial_cells_phase7.py::
        # TestNemoSshAvgFaceDepthGate (volume + tracer conserved; mode
        # measured conservation-inert vs min_rule at machine precision).
        "barotropic_face_depth": "nemo_ssh_avg",
        "barotropic_continuity_evaluation": "nemo_literal",
        "barotropic_transport_accumulation_evaluation": "nemo_literal",
        "barotropic_een_coefficient_evaluation": "nemo_literal",
        "barotropic_seed_evaluation": "nemo_literal",
        "barotropic_pgf_evaluation": "nemo_literal",
        # #1226 round 2 item 1: the barotropic substep loop's ENTRY seed
        # (U_bar/V_bar, lego's re-derived stand-in for NEMO's persistent
        # un_e/vn_e = puu_b/pvv_b(Kbb or Kmm)) uses the SAME NEMO ssh-average
        # face-depth rule as the in-substep flux above — matching how
        # puu_b/pvv_b are themselves finalized at the end of every prior step
        # (dynspg_ts.F90:963-966,978-979, the non-RK3/nn_bt_flt=2 branch this
        # card's namelist runs).  Meaningful on both the FE card (Kmm seed)
        # and the MLF card (Kbb before-level seed, barotropic_before_state) —
        # lands here (the shared base dict), not MLF-only.
        # MEASURED INERT AWAY FROM THE WATER-COLUMN FLOOR (2026-07-27, Y5
        # restart twin): the per-column rescale cancels in the
        # thickness-weighted mean (NEMO's own qco per-column e3u stretch
        # cancels identically) on DINO's deep-basin columns — the
        # entry-seed twin match is exact there.  NOT inert in general: where
        # ``max(sum_k h_face, min_water_column_m)`` binds asymmetrically
        # (shelf columns) at the production default
        # ``min_water_column_m=0.5``, the two modes diverge (an 11%
        # loop-entry velocity difference was reproduced) — see the
        # state.py field docstring and
        # ``TestBarotropicSeedFaceDepth::
        # test_shelf_column_floor_breaks_inertness_at_production_default``.
        "barotropic_seed_face_depth": "nemo_ssh_avg",
        # dynspg_ts.F90:484-500 seeds the window from the CARRIED uu_b/vv_b
        # (oce.F90:39,99) -- but NOT ON THIS CARD, and the reason is the
        # stepper DINO compiles.  legoESM's carried pair has ONE slot: the
        # substep loop commits the window-averaged external solution at the
        # end of a step and reads it back at the start of the next one.  That
        # is right under the RK3 stepper, whose end-of-step swap is
        # "Nrhs = Nbb ; Nbb = Naa ; Naa = Nrhs" (src/OCE/stprk3.F90:213,
        # compiled ppsrc line 216), so the committed pair IS the next step's
        # Kbb.  It is WRONG under the modified leap-frog, whose rotation is
        # "Nrhs = Nbb ; Nbb = Nnn ; Nnn = Naa ; Naa = Nrhs"
        # (cfgs/DINO/BLD/ppsrc/nemo/stpmlf.f90:577-580), which puts a value
        # committed at the end of step n at the NOW level on step n+1, not the
        # BEFORE level.  DINO compiles no key_RK3 (cfgs/DINO/cpp_DINO.fcm
        # declares only "key_qco key_vco_3d") and therefore runs stp_MLF
        # (cfgs/DINO/BLD/ppsrc/nemo/nemogcm.f90:185).  DINO also sets
        # ln_bt_fw = .false. (RUN_TRAJ/ocean.output:1074), so its window seed
        # takes the CENTRED branch and reads puu_b(:,:,Kbb) -- the BEFORE
        # level, one rotation older
        # (cfgs/DINO/BLD/ppsrc/nemo/dynspg_ts.f90:489-491).  A one-slot carry
        # cannot deliver that level, so selecting the RK3 arrangement here fed
        # the seed a state one time level too new.  This is a rollback to the
        # reduction-based seed that produced every certified DINO number, not
        # the faithful end state: NEMO does carry the pair prognostically, and
        # doing that on an MLF card needs a SECOND slot rotated with Nbb/Nnn.
        # That is named follow-up work, not started here.  MEASURED COST on the
        # certified from-rest month: day-30 wet 3-D temperature rms against
        # NEMO's RUN_TRAJ kt=960 went 2.040e-03 K -> 6.982e-03 K, a factor
        # 3.42, and stayed there for three weeks because no landing gate ran
        # DINO from rest.  This dict is the shared NEMO-DINO base, so the
        # forward-Euler card inherits the same value; only the MLF card was
        # measured, because the Euler card has its own step-5 implicit-solve
        # instability (round 184) and cannot complete the month.  See docs/ocean/fidelity/testcases/
        # nemo_testcases_l2_gyre_dino_month_regression_receipt.md.  The GYRE
        # testcase cards DO compile key_RK3 and keep the carried pair.
        "nemo_prognostic_barotropic_state": False,
        "barotropic_solver": "explicit_substep",
        "barotropic_time_filter": "nemo_boxcar_centred",
        "nemo_barotropic_filter_alpha": 0.0,
        # namdyn_vor: ln_dynvor_een — enstrophy-conserving EEN barotropic
        # Coriolis (node 16; cures the deep-equatorial jet velocity null mode).
        # "een_metric" = METRIC-COMPLETE: folds NEMO's e1v/r1_e1u + e2u/r1_e2v
        # scale factors into ffu/ffv EXACTLY (dynspg_ts.F90:1349-1379) — the
        # coefficients NEMO's dyn_cor_2D actually uses, so this is the strictly
        # more NEMO-faithful barotropic Coriolis for the card (discrete enstrophy
        # conservation exact on the Mercator grid).
        # NB (twin-verified 2026-07-19): the e1/e2 factors are a ~1% high-lat
        # correction and do NOT cure the |lat|~68deg 2dx ETA runaway — the FE
        # step-twin from the bridged NEMO restart still NaNs at s26 with
        # een_metric, nearly byte-identical to "een" (eta 868 vs 862 @s24). That
        # runaway is a free-surface 2dx eta mode fed through the barotropic
        # PGF/continuity coupling, NOT the Coriolis V->u averaging the EEN
        # restores; the faithful cure remains the standing barotropic free-
        # surface redesign. een_metric is kept as the faithful Coriolis choice.
        "barotropic_coriolis": "een_metric",
        # ln_bt_auto=T + rn_bt_cmax=0.8 => NEMO computes nn_e=23 for this exact
        # DINO 1deg grid at rn_Dt=2700 s (RUN_STEPDUMP/ocean.output: "in
        # iterations nn_e = 23", max courant 0.779). NOT the namelist fallback
        # nn_e=30 (only used when ln_bt_auto=F). Matches the boxcar window that
        # sets the step-averaged eta. Re-derive via barotropic_common.
        # nemo_auto_substeps if the grid or dt changes.
        "n_barotropic_substeps": 23,
        # -- Surface forcing (namusr_def: ln_ann_cyc=T seasonal cycle) --
        "forcing_annual_cycle": True,
        "wind_through_step": True,
        # trasbc.F90:152-153 live top-cell divisor (#1226) -- see
        # DINOConfig.surface_flux_divisor docstring.
        "surface_flux_divisor": "nemo_live",
        # traqsr.F90:665-712 qsr_2BD live gdepw ladder (#1226) -- see
        # DINOConfig.shortwave_penetration_ladder docstring.
        "shortwave_penetration_ladder": "nemo_live",
    },
    # --- L2 — Veros (Vallis nonlinear EOS, TKE, superbee, streamfunction/AB2). ---
    # Dycore identity: recipes.py::veros_faithful_v1 (rigid_lid → the builder
    # auto-applies ab2 + explicit_ab2 + ab2_scope="advective").
    "veros": {
        "eos": "veros_nonlin2",        # Veros eq_of_state_type=3 (Vallis 2008)
        "vmix_scheme": "tke",          # Veros enable_tke (canonical)
        "tracer_advection": "superbee",  # Veros Sweby superbee tracer flux
        "barotropic_solver": "rigid_lid",  # Veros external-mode streamfunction
        "gm_redi_slope_scheme": "triads",
        "ke_gradient_scheme": "centered",
    },
    # --- L2 — MITgcm (JMD95-family EOS, KPP, DST3 tracer, flux-form centered ---
    # momentum, explicit-AB2 face-f Coriolis, unsplit implicit free surface, AB2).
    # Dycore identity: recipes.py::mitgcm_v1.
    "mitgcm": {
        "eos": "unesco80",             # ≈ MITgcm JMD95Z (MDJWF not bit-exact)
        "vmix_scheme": "kpp",          # MITgcm pkg/kpp
        "tracer_advection": "dst3_multidim",  # MITgcm advScheme=80 (3-DST, multi-dim)
        "momentum_advection": "flux_form",    # MITgcm mom_fluxform
        "momentum_flux_scheme": "centered",   # MITgcm advScheme=2 (centered)
        "coriolis_scheme": "explicit_ab2",    # MITgcm 4-pt face-f Coriolis
        "outer_integrator": "ab2",            # MITgcm Adams-Bashforth
        "ab2_scope": "total",                 # MITgcm momDissip_In_AB=.TRUE.
        "barotropic_solver": "implicit_unsplit",  # implicitFreeSurface (unsplit)
        "ke_gradient_scheme": "centered",     # dropped under flux_form
    },
    # --- L2 — Oceananigans (TEOS-10 EOS, CATKE, WENO tracer + WENOVectorInvariant ---
    # momentum, implicit free surface, AB2). Dycore identity: recipes.py::
    # oceananigans_v1. Coriolis explicit_ab2 is [APPROX] for the vertex-f
    # enstrophy-conserving form (see oceananigans_recipe.py).
    "oceananigans": {
        "eos": "veros_gsw",            # TEOS-10 48-term (SeawaterPolynomials.TEOS10)
        "vmix_scheme": "catke",        # Oceananigans CATKEVerticalDiffusivity
        "tracer_advection": "weno7",   # Oceananigans WENO(order=7)
        "momentum_advection": "weno7",  # Oceananigans WENOVectorInvariant (PR #559)
        "coriolis_scheme": "explicit_ab2",  # [APPROX] face-f ~ vertex-f enstrophy
        "outer_integrator": "ab2",     # Oceananigans QuasiAdamsBashforth2 (default)
        "barotropic_solver": "implicit_cn",  # Oceananigans ImplicitFreeSurface
        # AB2 time-centering of F_slow (Oceananigans Gᵁ): without it the
        # explicit_ab2 × implicit_cn pairing integrates the barotropic-mode
        # Coriolis forward-Euler (unconditionally unstable; the diagnosed
        # DINO-oceananigans barotropic blowup).  Matches the Silvestri §5
        # jet stack, which validates this Coriolis routing WITH the flag.
        "barotropic_slow_forcing_ab2": True,
        "ke_gradient_scheme": "centered",
    },
}

# nemo_dino_kamm_mlf: the Kamm-2025 DINO card WITH NEMO's faithful Modified
# Leap-Frog time integrator (stp_MLF) and the combined-EEN Coriolis-in-RHS
# (ln_dynvor_een, (f+zeta)/e3f through the EEN triad). Inherits every nemo_dino_kamm
# block and overrides ONLY the integrator/Coriolis placement, so a controlled A/B
# vs nemo_dino_kamm isolates the time-integrator change. Node 19 (+ node 13) of the
# DINO wiring diagram.
DINO_RECIPES["nemo_dino_kamm_mlf"] = {
    **DINO_RECIPES["nemo_dino_kamm"],
    "outer_integrator": "leapfrog",       # NEMO stp_MLF (key_qco, no key_RK3)
    "vorticity_scheme": "een_total",      # ln_dynvor_een: (f+zeta) in the EEN triad
    "een_q_boundary": "nemo_live",        # vor_een keeps coast shear-zeta LIVE
                                          # (ln_dynvor_msk=F; no Neumann fill)
    "een_e3f_scheme": "nemo_avg",         # nn_e3f_typ=1: masked AVERAGE e3f
                                          # (dynvor.F90::vor_een, not min-rule)
    # dynvor.F90:791-792 weights the meridional transport by e1v (the V-face
    # zonal width) and :804 divides the assembled u-tendency by e1u,
    # symmetrically e2u/e2v for v. THIS IS WHAT NEMO ACTUALLY COMPUTES, so the
    # card ships it (#1455). Three reasons, in the order they matter:
    #   1. FAITHFULNESS. legoESM's AL81 triad used neither factor, which is the
    #      per-unit-width form -- a different operator on any grid whose
    #      metrics vary. Measured against NEMO's own dumped vorticity tendency
    #      on the one-step oracle state, supplying it closes 96-98% of the
    #      wall-row disagreement and 86% of the far interior. It is a GLOBAL
    #      fidelity correction that happened to be found at the wall.
    #   2. IT CONSERVES THE RIGHT INVARIANT. On a stretched grid the weighted
    #      form conserves the PHYSICAL kinetic-energy norm to roundoff (1e-16)
    #      while the unweighted one conserves kinetic energy per unit AREA
    #      instead, which is not a physical invariant. See
    #      tests/ocean/unit/test_een_metric_weighting.py, which asserts both
    #      directions.
    #   3. GATE-NEUTRAL, MEASURED -- not assumed. One controlled 90-day pair
    #      differing only in this field: all five acceptance-gate metrics PASS
    #      at 5x on both arms and EVERY move is inside its noise floor (the
    #      wall-row transport shifts 0.0062 Sv = 0.07x the floor). So there is
    #      no compensating-error risk here: nothing was bought and nothing was
    #      paid.
    # It also removes a standing internal inconsistency: the barotropic solver
    # has always run the metric-weighted EEN (barotropic_coriolis="een_metric"
    # below) while the 3-D momentum ran the unweighted one.
    # THE LESSON THIS CARRIES, because it cost a lane to learn: closing 96-98%
    # of an OPERATOR mismatch moved the 90-day TRANSPORT by 0.07 noise floors.
    # A tendency error and the transport error at the same place are DIFFERENT
    # OBJECTS, and closing one is not evidence about the other.
    "een_metric_weighting": "nemo",
    "coriolis_scheme": "explicit_ab2",    # Matsuno rotation OFF; Coriolis in the RHS
    "asselin_gamma": 0.1,                 # rn_atfp (plain Robert-Asselin, not Williams)
    # NEMO trazdf.F90:271-278 — combine tracer CONTENT (e3t·T), not bare
    # concentration, so the leap-frog conserves tracer content under the moving
    # z-star coordinate. The concentration form drifts +8.6e-6 in globally-
    # integrated heat over 200 forcing-free steps where NEMO drifts +3.4e-16
    # (#1226).
    "tracer_combine": "thickness_weighted",
    # #1492: NEMO applies the surface tracer flux as a TENDENCY on the Nrhs
    # RHS (tra_sbc.F90 -> tra_nxt/trazdf), not as a post-step mutation of the
    # NOW state.  Under the leap-frog the post-step form ("applied_now",
    # the DINOConfig default) is largely CANCELLED by the Asselin combine --
    # retention (1-2*gamma)/(2*(1-gamma)) = 4/9 at rn_atfp=0.1, i.e. ~56% of
    # every applied surface flux is thrown away.  MLF-only (the FE
    # nemo_dino_kamm card has no combine to cancel against and retains
    # 1.000000 either way), so it lands on THIS card.  Requires the run
    # driver's return_rate=True route (_check_surface_tendency_placement
    # raises on a mismatch) and --grid latlon (the MPAS applicator has no
    # return_rate= mode).
    "surface_tendency_placement": "leapfrog_rhs",
    # fix_eta_drift is left ON (measured 2026-07-26): NEMO has no analogue
    # (ssh_nxt is conservative by construction), and switching it OFF does
    # improve flux-form constancy 3.279e-05 -> 2.313e-05 because its uniform
    # eta shift is invisible to the tracer mass fluxes. BUT heat drift is
    # UNCHANGED (4.140e-06 -> 4.153e-06) while VOLUME drift degrades by four
    # orders (1.3e-11 -> 2.55e-07). So the fixer is not the content leak -- it
    # is MASKING a real volume non-conservation in the split-explicit
    # barotropic solve. Removing the mask without fixing the solver trades
    # exact volume for nothing. Fix the solver, then drop the fixer.
    # LIVE in-substep EEN barotropic Coriolis (node 16, NEMO dyn_cor_2D applied
    # each substep on ua_e/va_e): removes the pre-step 2D barotropic Coriolis
    # from F_slow (dynspg_ts:296-300) and re-applies the SAME EEN stencil live,
    # continuously restoring the C-grid 2Δx null mode. "een" is already inherited
    # from nemo_dino_kamm; "live" is what actually fires it under the leapfrog.
    "barotropic_coriolis_split": "live",
    # NEMO nn_bt_flt=2 FULL substep (dynspg_ts.F90 ts_bck_interp): the AB3
    # velocity predictor + the α=0 ssh half-step-back interpolation
    # (0.614/0.285/0.088/0.013) supply NEMO's built-in AM4 TEMPORAL DISSIPATION
    # of the 2Δx barotropic gravity-wave mode.  Under forward_euler (nemo_dino_kamm)
    # the FE numerical damping suppressed that mode with the plain boxcar
    # (nemo_boxcar_centred); the NEUTRAL leapfrog does NOT, so the equatorial
    # C-grid 2Δx eta checkerboard grows and blows the run at dt=2700 (~day 2)
    # WITHOUT this dissipation — the second half of the leapfrog barotropic
    # residual (residual #1b, alongside the Nbb before-level seed).  Boxcar
    # averaging + window are identical to nemo_boxcar_centred.
    "barotropic_time_filter": "nemo_boxcar_ab3",
    # Zero-deviation item 3 (#1226): NEMO ln_bt_fw=.FALSE. centres the
    # barotropic wind/emp slow forcing at ½(before+now) and the dyn_drg_init
    # drag residual at the BEFORE (Kbb) level (dynspg_ts.F90:392-421,
    # :1623-1636) -- the branch DINO's namelist actually runs. Only
    # meaningful under the leapfrog (requires outer_integrator="leapfrog",
    # validated at model construction), so it lands on THIS card only, not
    # the FE nemo_dino_kamm card (which matches NEMO's ln_bt_fw=T forward
    # branch, already uncentred).
    "barotropic_forcing_centred": True,
    # Zero-deviation item 4 (#1226): NEMO seeds the FROZEN in-window EEN
    # barotropic-Coriolis coefficients at Kmm=NOW (dyn_cor_2D_init(Kmm),
    # dynspg_ts.F90:355 + :1349-1379), while lego's legacy "window_start"
    # under the MLF before-level seed freezes them at Nbb.  Only differs
    # under the leapfrog's Nbb seed, so it lands on THIS card only (under
    # FE the window seed IS Kmm and the options coincide byte-identically).
    "barotropic_een_seed": "nemo_kmm",
    # ------------------------------------------------------------------
    # The NEMO-faithful depth-mean reconciliation PAIR (#1455 R6).
    #
    # These two knobs are ONE choice, not two: NEMO reconciles the 3-D
    # momentum depth mean TWICE per step, and which average the surviving
    # site aims at is fixed by the same namelist switch that decides what
    # the substep loop accumulated. Setting either alone runs a model that
    # is NEMO at neither site. Measured 2026-08-21 in the four-arm A/B
    # below; both are pinned here so a silent revert of one goes red
    # (tests/ocean/unit/test_partial_cells_phase7.py and
    # tests/ocean/unit/test_barotropic_after_reconcile.py).
    #
    # THE TWO NEMO SITES, re-read end to end in the build that ran
    # (oracle-builds/nemo5/nemo_5.0.2/cfgs/DINO/MY_SRC):
    #
    #   SITE 1 -- dynspg_ts.F90:1170-1172, inside dyn_spg, NOW level.
    #     "Correct velocities so that the barotropic velocity equals
    #      (un_adv, vn_adv) (in all cases)"
    #     puu(:,:,jk,Kmm) = ( puu(:,:,jk,Kmm) + un_adv(:,:)*r1_hu(:,:,Kmm)
    #                         - puu_b(:,:,Kmm) ) * umask(:,:,jk)
    #     un_adv is the TRANSPORT-weighted substep mean (accumulated
    #     :736 as za2*zhU*r1_e2u, normalised :999 by r1_wgt2s). It is a
    #     WITHIN-STEP advecting velocity for tracer advection and it is
    #     UNDONE before the Asselin filter at stpmlf.F90:787-790 -- the
    #     .NOT.ln_bt_fw branch, which is the branch DINO runs
    #     (RUN_90D_TWIN/namelist_cfg:353, ln_bt_fw=.false.) -- the two
    #     lines are algebraic inverses. So it never reaches the committed
    #     VELOCITY, and matching it there is matching a quantity NEMO
    #     throws away. It is NOT inert overall: tra_adv runs at
    #     stpmlf.F90:528, between site 1 and site 2, and advects with the
    #     un_adv-carrying velocity, so it does reach the committed TRACER
    #     state. That is why site 1 exists. legoESM routes its own Hu_avg
    #     to tracer advection on a separate path, so nothing here removes
    #     the transport average from the model -- only from the committed
    #     momentum.
    #
    #   SITE 2 -- stpmlf.F90:709 mlf_baro_corr, called :578 after dyn_zdf
    #     and before dyn_atf_qco, AFTER level, body :754-765. It installs
    #     uu_b(:,:,Kaa). On this card ln_dynadv_vec=.TRUE.
    #     (namelist_cfg:321), so dynspg_ts.F90:978-980 accumulates
    #     VELOCITIES (not transports) and :1001 normalises them -- i.e.
    #     uu_b(Kaa) is the PRIMARY, VELOCITY-weighted boxcar substep
    #     average, exactly. This is the reconciliation that survives into
    #     the committed state.
    #
    # Hence the faithful pair: aim the in-solve reconciliation at the
    # VELOCITY average (site 2's target, the one that survives), and run
    # NEMO's second site as well.
    #
    # WHAT SITE 2 DOES PHYSICALLY: it recomputes the column mean AFTER the
    # implicit vertical momentum solve and overwrites it with the
    # barotropic solver's own average -- i.e. it DELETES the vertical
    # solve's column-mean deposit. legoESM without it keeps that deposit.
    # Measured +17.9 m3/s2 per southern u-row on the 90-day twin, 12x
    # NEMO's OWN realized spin-up rate (+1.430; against legoESM's realized
    # rates of +0.66..+1.00 it is 18-27x), discarded by NEMO every step.
    #
    # THE FOUR-ARM A/B (90-day DINO twin at d27dc0909, same IC, NEMO's own
    # ladders, corrected clock, fp64, all stable; ACC gap = |lego - NEMO|
    # in Sv, gate = the 5-metric 90-day acceptance gate):
    #
    #             reconcile      2nd site   ACC gap   gate
    #   A         transport_avg  off         0.5965   4/5
    #   B         transport_avg  ON          0.3042   5/5
    #   C         velocity_avg   off         0.5694   4/5
    #   D  <--    velocity_avg   ON          0.4107   5/5   FAITHFUL, shipped
    #
    # WHY D AND NOT THE LOWER-SCORING-ON-ACC B (0.3042):
    #   1. B and D are NOT SEPARABLE on ACC. The single-run noise floor is
    #      0.091 Sv, so a DIFFERENCE of two runs carries sqrt(2)*0.091 =
    #      0.129 Sv. |B - D| = 0.107 Sv sits UNDER that bar. The same holds
    #      on all four density metrics (every B-vs-D difference is
    #      0.05x-0.16x its own floor). B and D are indistinguishable on all
    #      five gate metrics; "B scores better" is not a readable result.
    #   2. On the reduction that weights the physics, D is BEST by a wide
    #      margin and B is the WORST non-baseline arm. The band mean is an
    #      equal-weight mean over 13 u-rows, but five of them sit against
    #      the southern wall where NEMO's own 90-day spin-up torque is
    #      +0.119 against +18.465 for the other eight -- 0.6% of the band's
    #      physics carrying 72% of the band-mean deficit. Re-reduced over
    #      rows 6-13 (99.4% of NEMO's spin-up), closure vs arm A:
    #      B 37.5%, C 41.5%, D 61.9%.
    #      HONEST SCOPE ON THAT BAR: the pre-registration defined the >50%
    #      criterion on the EQUAL-WEIGHT 13-row band mean, and on THAT
    #      reduction BOTH arms miss (D 43.0%, B 48.5%). The rows-6-13
    #      re-reduction that D clears at 61.9% was chosen AFTER the arms
    #      ran, on the ground that the five wall rows carry 0.6% of the
    #      physics. So: the pre-registered bar is MISSED as written and met
    #      only on a post-hoc, physics-weighted reduction. That is a reason
    #      to prefer D over B on RANKING (the ranking inverts between the
    #      two reductions and the physics-weighted one is the defensible
    #      choice), NOT a claim that the bar was cleared as pre-registered.
    #      The criterion had a SECOND half -- ">50% closure AND the ACC gap
    #      shrinking toward the floor" -- which D does satisfy (0.5965 ->
    #      0.4107). Both verdicts live in
    #      PHASE2_R6_alignment_and_prereg.md.
    #   3. Highest-tier evidence, a MATCHED-STATE first step (legoESM
    #      stepping the state bit-identical to NEMO's restart, against
    #      NEMO's own first step -- same state, one variable, above any
    #      90-day trajectory metric). Band-mean barotropic-solve torque:
    #      transport_avg 0.524 vs NEMO 0.936 (diff -0.413); velocity_avg
    #      0.993 vs NEMO 0.936 (diff +0.057). NEMO's own average matches
    #      NEMO 7.2x better on a matched state.
    #   NOTE ON B's NOMINAL ACC EDGE: by point 1 it is UNREADABLE, so no
    #   mechanism is needed and none is asserted. Two errors partially
    #   cancelling in B is one PLAUSIBLE reading (e1acaa685) and nothing
    #   measured here isolates a second error; the recorded status is
    #   "cause unknown, not guessed", and it stays that way. Reading a
    #   mechanism off a sub-floor difference is the exact error retracted
    #   in 4d531d5da, retraction 4(b).
    #
    # REMAINING LEDGER, stated so nobody reads this as closed. TWO
    # SEPARATE open quantities -- do not merge them, they are different
    # scales and different evidence:
    #
    #   (i) 0.411 Sv of ACC gap survives arm D, and NO named structural
    #       DIFF between the two models is left to own it. Cause UNKNOWN;
    #       no candidate is named here, because naming one without
    #       evidence is the failure mode this campaign already paid for.
    #
    #   (ii) the +0.296 m3/s2 per-row ZDF-bt residue -- the part of the
    #       implicit vertical solve's column-mean deposit that legoESM
    #       still retains where NEMO discards all of it. Three mechanisms
    #       contribute and no measurement separates them; all PLAUSIBLE:
    #         (a) LEADING, and a legoESM defect in its own right: the
    #             implicit momentum solve builds its u-face control volume
    #             with interp_cell_to_uface on an ALREADY-MASKED
    #             thickness, so at a staircase face it returns HALF a
    #             thickness where NEMO's umask is 0. NEMO's rule is to
    #             average the face thickness on the UNMASKED reference
    #             ladder and mask AFTER (filed that way, not as "use the
    #             min rule"); latlon_cgrid_operators.py's own docstring
    #             states the house rule this violates for layer thickness.
    #             HOW IT MOVES A TRANSPORT: the bias is in the COLUMN
    #             DIVISOR -- sum_k dz_u picks up a half thickness at every
    #             staircase level, inflating H_u and shrinking the depth
    #             mean the reconciliation installs. The adjacent guard does
    #             NOT already fix it: the face VISCOSITY is masked with a
    #             3-D face mask, but the control volume is not, and the
    #             u-mask applied to the solve is the 2-D surface mask
    #             broadcast down. Nor does retraction 6 ("DINO has no
    #             partial steps") neutralise it -- full-step z still has a
    #             staircase and the thickness is still pre-masked.
    #             Named, not fixed, not measured.
    #         (b) the wet-column floor/weighting difference between the
    #             two divisor conventions.
    #         (c) in-matrix bottom drag, which makes the implicit solve
    #             genuinely non-mean-preserving rather than merely
    #             re-weighted.
    # ------------------------------------------------------------------
    # CONSEQUENCE FOR CALLERS: barotropic_after_reconcile has a site only in
    # the leap-frog family, so since this flip
    # `run_dino.py --recipe nemo_dino_kamm_mlf --outer-integrator forward_euler`
    # (or ab2) RAISES at model construction instead of silently running a
    # different composition. That is the dispatch gate doing its job, but it is
    # a new way for a previously-working command line to stop; override with
    # barotropic_after_reconcile="off" if a non-leapfrog arm is what you want.
    "barotropic_reconcile_target": "velocity_avg",
    "barotropic_after_reconcile": "nemo_mlf_baro_corr",
    # Phase-2 #1317 T4/T8/T13: TKE closure axes that read the leap-frog
    # BEFORE (Nbb) state (state.u_before/v_before, state.T_before/S_before)
    # — meaningful ONLY under the MLF integrator (construction raises
    # otherwise), so they land on THIS card only, not the FE nemo_dino_kamm
    # card (which has no before-state and keeps the FE-frame fidelity
    # ceiling: squared_centered shear + step_entry rn2b, the same class as
    # this card's other FE-frame notes).
    # #1226 sh2_walk.py Candidate E/F: "nemo_face_native" supersedes the
    # earlier "nemo_burchard" (time-level-only) fix -- the walk found the
    # T-point-collapse-before-differencing geometry, not the now×before
    # cross term, is the DOMINANT gap (corr 0.982/ratio 0.975 vs the
    # squared-centered form's undershoot; the cross term alone moved
    # corr/ratio by <0.002 on top of the geometry fix). Requires
    # outer_integrator="leapfrog" (construction raises otherwise) and a
    # per-level wet mask (z_coord.is_active) -- both hold on this card.
    "tke_shear_production": "nemo_face_native",  # zdfsh2 face-native shear
    # #1455 sh2 avm-weighting: "tpoint" (the default this card used to
    # inherit) factors K_M OUT of the face sum -- NEMO's zsh2u carries the
    # avm SUM ``p_avm(ji+1)+p_avm(ji)`` = 2*mi(avm) (zdfsh2.F90:80), so the
    # 0.25 at :93 nets out to mi[mi(avm)*S], NOT 0.25*K*sum(S). Measured:
    # legoESM's Z = p_avm/(p_sh2+rn_bshear) ran a FLAT median 2.0114x
    # NEMO's, and selecting "nemo_face" drove that to 1.0057.
    # (2026-08: that 2x has since ALSO been fixed AT SOURCE --
    # vertical_shear_face_native's prefactor is now 0.5, so "tpoint" is no
    # longer a half.  NOT RE-MEASURED post-fix: on the numbers above,
    # post-fix "tpoint" would land at 2.0114/2 = 1.0057, i.e. the SAME
    # place as "nemo_face" at that spy point -- so the residual 0.57% is
    # NOT attributable to the spatially-varying-avm term there, and no
    # causal claim is made for keeping "nemo_face" beyond its being the
    # literal transcription.  Re-measure both post-fix before quoting a
    # difference.)  "nemo_face" keeps avm INSIDE the face sum
    # (_shared.avm_weighted_shear_production) and is the literal
    # zdfsh2.F90:80-94 transcription. Requires tke_shear_production=
    # "nemo_face_native" (tke.py:2110/2314 dispatch raises otherwise) ->
    # MLF-only, same class as the two axes above.
    "tke_shear_avm_weighting": "nemo_face",   # zdfsh2 avm INSIDE the face sum
    "tke_n2_time_level": "nemo_before",       # true rn2b for Prandtl/Langmuir
    # zdfevd trigger arms at NEMO's own time levels: rn2 on Nnn tracers, rn2b
    # on Nbb tracers, BOTH on Nnn geometry (MY_SRC/stpmlf.F90:186-187 ->
    # zdfevd.F90:93-94/:119-120). Without this the leap-frog's arm 1 is the
    # POST-EXPLICIT Kaa state (and carries Kaa eta, hence Kaa gdept), which
    # fires EVD on cells NEMO leaves alone. MLF-only: it consumes the genuine
    # Nbb level that "tke_n2_time_level": "nemo_before" above threads.
    "convection_evd_n2_time_level": "nemo_now_before",
}

# L2 cards select lat-lon-C-grid-only blocks (flux-form / WENO momentum, AB2
# outer, rigid-lid / unsplit free surface); the L1 cards are grid-portable but
# the DINO recipe surface is scoped to lat-lon for the intercomparison.
DINO_L2_RECIPES: frozenset[str] = frozenset({"veros", "mitgcm", "oceananigans"})


def dino_config_for_recipe(recipe: str,
                           base: DINOConfig | None = None) -> DINOConfig:
    """Return a ``DINOConfig`` overlaid with the named model recipe's blocks.

    ``recipe`` is one of :data:`DINO_RECIPES` (``legoesm_default``,
    ``nemo_paper``, ``nemo_dino_kamm``, ``veros``, ``mitgcm``,
    ``oceananigans``). ``nemo_dino_kamm`` is the COMPLETE NEMO-faithful card
    (Kamm et al. 2025) — every setting explicit + cited to the NEMO namelist,
    vs ``nemo_paper``'s partial overlay that inherits legoESM defaults. The
    recipe is a
    PURE CONFIG overlay (splatted via ``dataclasses.replace``) selecting shared
    canonical legoESM blocks — no bespoke solver.

    Parameters
    ----------
    recipe : str
        A key of :data:`DINO_RECIPES`.
    base : DINOConfig, optional
        Base config to overlay (default a fresh ``DINOConfig()``); pass one to
        combine a recipe with non-scheme setup tweaks (``dt``, grid extent).

    Returns
    -------
    DINOConfig

    Raises
    ------
    ValueError
        On an unknown recipe name (dispatch hardening — a typo must fail loudly,
        never silently select a default).
    """
    import dataclasses
    if recipe not in DINO_RECIPES:
        raise ValueError(
            f"unknown DINO recipe {recipe!r}; choose from "
            f"{sorted(DINO_RECIPES)}")
    if base is None:
        base = DINOConfig()
    return dataclasses.replace(base, **DINO_RECIPES[recipe])


# ---------------------------------------------------------------------
# Phase 2B — Analytical bathymetry (Appendix A; ported from
# vopikamm/DINO@v0.2.0 MY_SRC/usrdef_zgr.F90)
# ---------------------------------------------------------------------

def _smooth_step(x, a: float, b: float):
    """Quintic smooth step: 6t⁵ - 15t⁴ + 10t³ with t = (x-a)/(b-a) clipped.

    Paper eq A2; matches Zenodo `smooth_step` (zgr_lib lines 823-825).
    Returns 0 for x ≤ a, 1 for x ≥ b, smooth in between.
    """
    return smoothstep_quintic((x - a) / (b - a))


def _exp_bathy(x, x_left: float, x_right: float, width: float,
               dist_lam: float, dist_taper: float):
    """Tapered exponential — paper eq A1, matches Zenodo `exp_bathy`.

    Three-piece piecewise function: 0 outside [x_left, x_right], rises
    via tapered exponential to 1 in the interior.
    """
    znorm = 1.0 + jnp.exp(-width / dist_lam)

    # Left taper region: x ∈ [x_left, x_left + dist_taper]
    s_left = _smooth_step(x, x_left, x_left + dist_taper)
    val_left = (1.0 - jnp.exp(-(x - x_left) / dist_lam) / znorm) * (1.0 - s_left) + s_left

    # Right taper region: x ∈ [x_right - dist_taper, x_right]
    s_right = 1.0 - _smooth_step(x, x_right - dist_taper, x_right)
    val_right = (1.0 - jnp.exp((x - x_right) / dist_lam) / znorm) * (1.0 - s_right) + s_right

    in_left = (x >= x_left) & (x < x_left + dist_taper)
    in_right = (x > x_right - dist_taper) & (x <= x_right)
    in_interior = (x >= x_left + dist_taper) & (x <= x_right - dist_taper)

    return jnp.where(
        in_left, val_left,
        jnp.where(in_right, val_right,
                  jnp.where(in_interior, jnp.ones_like(x),
                            jnp.zeros_like(x))),
    )


def _gauss_ring(lon, lat, lon0: float, lat0: float, ring_radius: float,
                dist_lam: float, depth_top: float, depth_bot):
    """Gaussian ring centered at (lon0, lat0) with given radius.

    Matches Zenodo `gauss_ring`:
      arg = (-x² - y² + 2·rad·sqrt(x²+y²) - rad²) / dist_lam²
          = -(sqrt(x²+y²) - rad)² / dist_lam²

    Returns depth_bot away from the ring, depth_top on the ring.
    `depth_bot` may be a scalar or an array (e.g., the underlying
    bathymetry, so the ring can only shoal — never deepen — a column).
    """
    x = lon - lon0
    y = lat - lat0
    r = jnp.sqrt(x**2 + y**2)
    arg = -(r - ring_radius) ** 2 / dist_lam ** 2
    return (depth_top - depth_bot) * jnp.exp(arg) + depth_bot


def dino_bathymetry(lon_deg, lat_deg, cfg: DINOConfig | None = None):
    """Build DINO basin bathymetry at the given (lon, lat) points.

    Ports the analytical bathymetry construction from Kamm et al. 2025
    Appendix A (eqs A1-A5) and the upstream NEMO source
    (vopikamm/DINO@v0.2.0 MY_SRC/usrdef_zgr.F90, nn_botcase=1, the
    "bowl_cosh" basin).

    The Mid-Atlantic Ridge is intentionally omitted (paper Sect 2.2;
    `ln_mid_ridge=.false.` in the upstream namelist).

    Sign convention: ``H_bathy`` is positive (depth below sea level),
    bounded between ``H_shallow`` (at coasts) and ``H_deep`` (in the
    deep interior), and ``H_sill`` along the Drake-passage sill ring.

    Parameters
    ----------
    lon_deg, lat_deg : array
        Same-shape arrays of longitudes/latitudes in degrees. Can be
        any rank (will broadcast).
    cfg : DINOConfig, optional
        DINO configuration; defaults to ``DINOConfig()``.

    Returns
    -------
    H_bathy : array
        Same shape as ``lon_deg``. Depth in meters (positive).
    """
    if cfg is None:
        cfg = DINOConfig()

    lon_deg = jnp.asarray(lon_deg)
    lat_deg = jnp.asarray(lat_deg)

    # Domain extents
    lon_min = cfg.lon_west_deg
    lon_max = cfg.lon_east_deg
    lat_min = -cfg.lat_max_deg
    lat_max = cfg.lat_max_deg

    width_lon = lon_max - lon_min     # = 50°
    cha_min = cfg.channel_lat_south_deg
    cha_max = cfg.channel_lat_north_deg
    cha_width = cfg.channel_width_deg  # = 20°

    # Length scales (degrees) — note the Mercator correction on the
    # meridional scale matches the Zenodo code, NOT the paper text.
    # The code computes dist_phi = cos(rad·phi_max) · rn_distLam, which
    # SHRINKS the meridional taper length at high latitudes. Paper text
    # writes s_phi = cos(rad·phi_max) · s_lambda, which is the inverse
    # convention. Trusting the code (produces Fig 1).
    dist_lam_deg = 1.0 / cfg.s_lambda_inv_deg                              # 3°
    dist_phi_deg = math.cos(math.radians(cfg.lat_max_deg)) * dist_lam_deg  # ~1.03°

    # ------------------------------------------------------------------
    # Channel modification (paper eq A4): inside the channel band, the
    # zonal walls vanish so the flow is re-entrant.
    # ------------------------------------------------------------------
    g_phi_cha = _exp_bathy(
        lat_deg, cha_min, cha_max,
        width=width_lon, dist_lam=dist_lam_deg, dist_taper=cha_width / 2.0,
    )
    g_lambda = _exp_bathy(
        lon_deg, lon_min, lon_max,
        width=width_lon, dist_lam=dist_lam_deg, dist_taper=cha_width / 2.0,
    )
    # In the channel band, force g_lambda = 1 (no zonal walls)
    g_lambda = g_lambda * (1.0 - g_phi_cha) + g_phi_cha

    # Meridional taper for the full N/S extent (paper eq A3)
    g_phi = _exp_bathy(
        lat_deg, lat_min, lat_max,
        width=width_lon, dist_lam=dist_phi_deg, dist_taper=cha_width / 2.0,
    )

    # Bathymetry: deep at interior (g=1), shallow at boundaries (g=0)
    bathy = g_lambda * g_phi * (cfg.H_deep - cfg.H_shallow) + cfg.H_shallow

    # ------------------------------------------------------------------
    # Drake-passage sill (paper eq A5): Gaussian ring anchored at the
    # western wall, extending east into the channel. Only allowed to
    # SHOAL the column (depth_bot=bathy means it never deepens).
    # ------------------------------------------------------------------
    sill_taper = _smooth_step(
        lon_deg,
        cfg.sill_lon_m_deg,
        cfg.sill_lon_m_deg + cfg.sill_gaussian_width_s,
    )
    ring_radius = cha_width / 2.0  # zrad in Zenodo code
    sill = _gauss_ring(
        lon_deg, lat_deg,
        lon0=cfg.sill_lon_m_deg,
        lat0=cfg.sill_lat_m_deg,
        ring_radius=ring_radius,
        dist_lam=cfg.sill_gaussian_width_s,
        depth_top=cfg.H_sill,
        depth_bot=bathy,
    )
    bathy = sill_taper * sill + (1.0 - sill_taper) * bathy

    return bathy


# ---------------------------------------------------------------------
# Phase 2C — Surface forcing (Sect 2.3, Appendix B; ported from
# vopikamm/DINO@v0.2.0 MY_SRC/usrdef_sbc.F90)
#
# Surprising findings vs paper text (locked in 2026-05-14):
# - Wind interpolation is NOT PCHIP; the Zenodo source uses cubic
#   Hermite smooth-step (3-2s)·s² between adjacent (lat, tau) knots.
#   See `znl_cbc` in usrdef_sbc.F90.
# - Temperature restoring T*(lat) uses sin((φ+φ_max)·π/(φ_max-φ_min))
#   which is algebraically equivalent to cos(π·φ/L_φ) with L_φ=140 —
#   paper's cosine form is correct.
# - Q_sr (annual mean) is the time-average of the seasonal eq B5,
#   computed by numerical quadrature over a 360-day year.
# - Q_sr / non-solar split (paper eq 8) is applied where the
#   restoring tendency is evaluated, NOT here.
# ---------------------------------------------------------------------

def dino_wind_stress(lat_deg, cfg: DINOConfig | None = None):
    """Zonal wind stress τ_u(lat) using cubic Hermite smooth-step
    interpolation between (lat, tau) knots — matches Zenodo `znl_cbc`.

    Each segment is interpolated with `(3 - 2s)·s²` where
    s = clamp((φ - φ_left) / (φ_right - φ_left), 0, 1). This is a
    cubic with zero derivative at both endpoints — smoother than
    linear interpolation, NOT a true PCHIP.

    Parameters
    ----------
    lat_deg : array
        Latitude in degrees.
    cfg : DINOConfig, optional

    Returns
    -------
    tau_u : array, same shape as lat_deg
        Zonal wind stress [N/m²]. Purely zonal (no meridional component).
    """
    if cfg is None:
        cfg = DINOConfig()

    lat_deg = jnp.asarray(lat_deg, dtype=jnp.float64)
    lats = jnp.asarray(cfg.wind_tau_lats_deg, dtype=jnp.float64)
    taus = jnp.asarray(cfg.wind_tau_values, dtype=jnp.float64)

    if cfg.dino_wind_profile_evaluation == "factored_smoothstep":
        # Legacy interval construction.  Keep its tie behaviour and arithmetic
        # graph intact for every non-oracle card.
        idx = jnp.clip(
            jnp.searchsorted(lats, lat_deg, side="right") - 1,
            0, lats.shape[0] - 2,
        )
    elif cfg.dino_wind_profile_evaluation == "nemo_literal":
        # usrdef_sbc.F90:611-623: choose the closest node, then the adjacent
        # node on the side containing phi.  DINO grid latitudes remain inside
        # the endpoint nodes; clipping also preserves the documented constant
        # continuation for direct callers outside that interval.
        nearest = jnp.argmin(
            jnp.abs(lat_deg[..., None] - lats), axis=-1)
        idx = jnp.where(lats[nearest] - lat_deg <= 0.0,
                        nearest, nearest - 1)
        idx = jnp.clip(idx, 0, lats.shape[0] - 2)
    else:
        raise ValueError(
            "dino_wind_profile_evaluation must be 'nemo_literal' or "
            f"'factored_smoothstep', got "
            f"{cfg.dino_wind_profile_evaluation!r}")
    lat_lo = lats[idx]
    lat_hi = lats[idx + 1]
    tau_lo = taus[idx]
    tau_hi = taus[idx + 1]

    s = jnp.clip((lat_deg - lat_lo) / (lat_hi - lat_lo), 0.0, 1.0)
    if cfg.dino_wind_profile_evaluation == "nemo_literal":
        # Preserve the left-associated Fortran expression at
        # cfgs/DINO/MY_SRC/usrdef_sbc.F90:632.
        return tau_lo + (tau_hi - tau_lo) * (3.0 - 2.0 * s) * s ** 2
    weight = (3.0 - 2.0 * s) * s ** 2
    return tau_lo + (tau_hi - tau_lo) * weight


def dino_T_star_annual_mean(lat_deg, cfg: DINOConfig | None = None):
    """Annual-mean temperature restoring target T*(lat), per paper eq B1.

    T*(φ) = T*_n/s + (T*_eq - T*_n/s) · cos(π·φ/L_φ)

    where the n/s subscript switches at the equator. L_φ = 140°.
    Equivalent to the sin-form used in the Zenodo source.
    """
    if cfg is None:
        cfg = DINOConfig()
    lat = jnp.asarray(lat_deg)
    T_star_ns = jnp.where(lat <= 0.0, cfg.T_star_s_mean, cfg.T_star_n_mean)
    # Use cos form (paper); equivalent to NEMO's sin((φ+φ_max)π/L_φ).
    profile = jnp.cos(jnp.pi * lat / cfg.L_phi_deg)
    return T_star_ns + (cfg.T_star_eq - T_star_ns) * profile


def dino_S_star(lat_deg, cfg: DINOConfig | None = None):
    """Salinity restoring target S*(lat) with equatorial Gaussian dip
    per paper eq B2 / Zenodo source.

    S*(φ) = S*_n/s + (S*_eq - S*_n/s) · (1 + cos(2π·φ/L_φ))/2
            − 1.25·exp(−φ²/7.5²)
    """
    if cfg is None:
        cfg = DINOConfig()
    lat = jnp.asarray(lat_deg)
    S_star_ns = jnp.where(lat <= 0.0, cfg.S_star_s, cfg.S_star_n)
    cos_factor = (1.0 + jnp.cos(2.0 * jnp.pi * lat / cfg.L_phi_deg)) / 2.0
    dip = cfg.S_star_eq_dip_amp * jnp.exp(
        -(lat ** 2) / cfg.S_star_eq_dip_sigma_deg ** 2,
    )
    return S_star_ns + (cfg.S_star_eq - S_star_ns) * cos_factor - dip


def dino_Q_sr_annual_mean(lat_deg, cfg: DINOConfig | None = None,
                          n_days: int = 360):
    """Annual-mean Q_sr(lat) by trapezoid quadrature of paper eq B5
    over a 360-day year.

    Computed once at config time (NumPy-side); result is a JAX array.
    Not just `230·cos(φ)` — the polar-night max(., 0) clipping makes
    the high-latitude annual mean fall off faster than cos(φ).

    Parameters
    ----------
    lat_deg : array
    cfg : DINOConfig, optional
    n_days : int
        Number of days per year used for quadrature (DINO uses 360).

    Returns
    -------
    Q_sr_bar : array, same shape as lat_deg, in W/m².
    """
    if cfg is None:
        cfg = DINOConfig()
    lat = np.asarray(lat_deg, dtype=np.float64)
    days = np.arange(1, n_days + 1, dtype=np.float64)
    # Broadcast: (n_days, *lat.shape)
    decl = cfg.solar_declination_amp_deg * np.cos(
        np.pi * (days - 171.0) / 180.0,
    )
    decl_b = decl.reshape((n_days,) + (1,) * lat.ndim)
    arg = np.pi / 180.0 * (lat[None, ...] - decl_b)
    q = np.maximum(cfg.Q_sr_amp * np.cos(arg), 0.0)
    return jnp.asarray(q.mean(axis=0))


def dino_seasonal_cosines(t_seconds, cfg: DINOConfig | None = None):
    """Seasonal phase cosines (usrdef_sbc.F90 compute_day_of_year).

    360-day year; ``c1`` peaks at 21 June (solar declination phase),
    ``c2`` at 21 July (T* phase, one month lag)::

        c1 = cos( (t - 21 Jun) / (half year) * pi )
        c2 = cos( (t - 21 Jul) / (half year) * pi )

    ``t_seconds`` is the model time with NEMO's convention (kt*dt, first
    step ends at t = dt).  Pure jnp; traced-time safe.
    """
    year_h = 360.0 * 24.0
    zt = jnp.mod(jnp.asarray(t_seconds) / 3600.0, year_h)
    half = year_h / 2.0
    c1 = jnp.cos((zt - 171.0 * 24.0) / half * jnp.pi)   # 21 June  (day 171)
    c2 = jnp.cos((zt - 201.0 * 24.0) / half * jnp.pi)   # 21 July  (day 201)
    return c1, c2


def dino_T_star_seasonal(lat_deg, t_seconds, cfg: DINOConfig | None = None):
    """Seasonal T*(lat, t) — usrdef_sbc case 4 with ln_ann_cyc.

    Boundary values swing with the 21-July cosine, ASYMMETRICALLY
    (oracle: south -0.5*c2, north +3.0*c2); the meridional profile is
    the same Munday cosine as the annual-mean form.
    """
    if cfg is None:
        cfg = DINOConfig()
    lat = jnp.asarray(lat_deg)
    _, c2 = dino_seasonal_cosines(t_seconds, cfg)
    T_s = cfg.T_star_s_mean - cfg.T_star_seasonal_amp_s * c2
    T_n = cfg.T_star_n_mean + cfg.T_star_seasonal_amp_n * c2
    T_star_ns = jnp.where(lat <= 0.0, T_s, T_n)
    profile = jnp.cos(jnp.pi * lat / cfg.L_phi_deg)
    return T_star_ns + (cfg.T_star_eq - T_star_ns) * profile


def dino_Q_sr_seasonal(lat_deg, t_seconds, cfg: DINOConfig | None = None):
    """Seasonal Q_sr(lat, t) — usrdef_sbc eq B5 with the annual cycle:

        Q_sr = max( Q0 * cos( pi*(lat - 23.5*c1)/180 ), 0 )

    The declination follows the 21-June cosine; the polar-night clip is
    the max(., 0).  Annual mean of this field == dino_Q_sr_annual_mean
    (same phase convention; locked by test).
    """
    if cfg is None:
        cfg = DINOConfig()
    lat = jnp.asarray(lat_deg)
    c1, _ = dino_seasonal_cosines(t_seconds, cfg)
    decl = cfg.solar_declination_amp_deg * c1
    arg = jnp.pi / 180.0 * (lat - decl)
    return jnp.maximum(cfg.Q_sr_amp * jnp.cos(arg), 0.0)



# ---------------------------------------------------------------------
# Phase 2C-extra — Surface tendency functions with Q_sr / non-solar
# split (paper eqs 7-9). Grid-agnostic: operate on whatever shape the
# surface T, S, T*, S*, Q_sr arrays have. The DINO module owns these
# because the general restoring/wind APIs in legoESM use simpler forms
# (timescale instead of heat-flux coefficient; no Q_sr split).
# ---------------------------------------------------------------------

def dino_top_layer_heat_flux_split(T_sfc_C, T_star, Q_sr,
                                    cfg: DINOConfig | None = None):
    """Surface heat-flux split per paper eq 8.

    Q_ns = A_Θ · (T* − T) − Q_sr     (non-solar; applied to top layer)
    Q_sr = Q_sr                        (solar; distributed via Jerlov)

    Both in W/m². The solar component is returned unchanged so the
    caller can apply it to the column via legoESM's
    ``shortwave_penetration`` module.

    Parameters
    ----------
    T_sfc_C : array
        Top-layer temperature [°C].
    T_star : array
        Restoring target [°C], same shape as T_sfc_C.
    Q_sr : array
        Surface solar flux [W/m²], same shape as T_sfc_C.
    cfg : DINOConfig, optional

    Returns
    -------
    Q_ns : array
    Q_sr : array (passed through unchanged)
    """
    if cfg is None:
        cfg = DINOConfig()
    Q_ns = cfg.A_theta * (T_star - T_sfc_C) - Q_sr
    return Q_ns, Q_sr


def dino_top_layer_T_tendency(T_sfc_C, T_star, Q_sr, dz_0,
                               cfg: DINOConfig | None = None):
    """Top-layer temperature tendency from non-solar heat flux (eq 8).

      dT/dt|_top = (A_Θ · (T* − T) − Q_sr) / (ρ₀ · c_p · dz_0)

    Solar penetration through the column is NOT included here — apply
    via Jerlov-I shortwave penetration separately.
    """
    if cfg is None:
        cfg = DINOConfig()
    Q_ns, _ = dino_top_layer_heat_flux_split(T_sfc_C, T_star, Q_sr, cfg)
    return Q_ns / (cfg.rho_0 * cfg.c_p * dz_0)


def dino_top_layer_S_tendency(S_surface, S_star, dz_0,
                               cfg: DINOConfig | None = None):
    """Top-layer salinity tendency from Haney-style restoring (eq 9).

      dS/dt|_top = A_S · (S* − S) / (ρ₀ · dz_0)
    """
    if cfg is None:
        cfg = DINOConfig()
    return cfg.A_S * (S_star - S_surface) / (cfg.rho_0 * dz_0)


def dino_top_layer_u_tendency(tau_u, dz_0,
                               cfg: DINOConfig | None = None):
    """Top-layer zonal-velocity tendency from wind stress (eq 7).

      dU/dt|_top = τ_u / (ρ₀ · dz_0)
    """
    if cfg is None:
        cfg = DINOConfig()
    return tau_u / (cfg.rho_0 * dz_0)


# ---------------------------------------------------------------------
# Phase 2D — Initial conditions (Appendix D; ported from
# vopikamm/DINO@v0.2.0 MY_SRC/usrdef_istate.F90)
#
# Note: paper eq D4-D5 has a typo. The formula reads
#   T̃(φ,z) = (Θ(z) - Θ|_{z=0}) · (φ_1 - |φ|)/φ_1 + Θ|_{z=0}
# but the surrounding text says "towards bottom values at the poles"
# and the Zenodo source uses `zTbot` (depth-bottom value), not z=0.
# We follow the source / text, not the equation: at the poles, columns
# are isothermal/isohaline at the deep-abyss value (~4°C, ~35.12 g/kg).
# ---------------------------------------------------------------------

def dino_T_profile_1d(z_pos):
    """Equatorial 1D temperature profile Θ(z) per paper eq D2 / Zenodo
    source (usrdef_istate.F90, case 1 vertical profile).

    Parameters
    ----------
    z_pos : array
        Depth (positive down) in meters.

    Returns
    -------
    T : array
        Temperature in °C, same shape as ``z_pos``.
    """
    z = jnp.asarray(z_pos)
    deep = 16.0 - 12.0 * jnp.tanh((z - 400.0) / 700.0)
    shallow = (
        15.0 * (1.0 - jnp.tanh((z - 50.0) / 1500.0))
        - 1.4 * jnp.tanh((z - 100.0) / 100.0)
        + 7.0 * (1500.0 - z) / 1500.0
    )
    weight_deep = (1.0 - jnp.tanh((500.0 - z) / 150.0)) / 2.0
    weight_shallow = (1.0 - jnp.tanh((z - 500.0) / 150.0)) / 2.0
    return deep * weight_deep + shallow * weight_shallow


def dino_S_profile_1d(z_pos):
    """Equatorial 1D salinity profile S(z) per paper eq D3 / Zenodo
    source (usrdef_istate.F90).

    Parameters
    ----------
    z_pos : array
        Depth (positive down) in meters.

    Returns
    -------
    S : array
        Absolute salinity in g/kg, same shape as ``z_pos``.
    """
    z = jnp.asarray(z_pos)
    deep = 36.25 - 1.13 * jnp.tanh((z - 305.0) / 460.0)
    shallow = (
        35.55 + 1.25 * (5000.0 - z) / 5000.0
        - 1.62 * jnp.tanh((z - 60.0) / 650.0)
        + 0.2 * jnp.tanh((z - 35.0) / 100.0)
        + 0.2 * jnp.tanh((z - 1000.0) / 5000.0)
    )
    weight_deep = (1.0 - jnp.tanh((500.0 - z) / 150.0)) / 2.0
    weight_shallow = (1.0 - jnp.tanh((z - 500.0) / 150.0)) / 2.0
    return deep * weight_deep + shallow * weight_shallow


def dino_initial_T_S(
    lat_deg,
    z_full_ref,
    cfg: DINOConfig | None = None,
    *,
    phi_max_deg: float | None = None,
    t_bot: float | None = None,
    s_bot: float | None = None,
):
    """Compute T(lat, z) and S(lat, z) initial conditions for DINO.

    Applies the meridional gradient (paper eq D4-D5 / Zenodo "case 4"):

      T̃(φ, z) = (T_1D(z) - T_bot) · (φ_max - |φ|) / φ_max + T_bot

    At the equator (|φ|=0): T̃ = T_1D(z) (full equatorial profile).
    At the poles (|φ|=φ_max): T̃ = T_bot for all z (isothermal abyssal
    columns — promotes high-latitude deep convection).

    Parameters
    ----------
    lat_deg : array, shape (..., n_lat) or any broadcastable shape
        Latitude in degrees.
    z_full_ref : array, shape (n_levels,)
        Cell-center z values (legoESM convention: NEGATIVE below
        surface). Internally converted to positive depths.
    cfg : DINOConfig, optional
    phi_max_deg, t_bot, s_bot : float, optional
        NEMO ``usr_def_istate`` (case 4) BIT-EXACT overrides. NEMO computes
        the meridional-blend anchors from the *actual model grid*, not the
        1-D reference profile:

        * ``phi_max_deg`` = ``MAXVAL(gphit)`` — the poleward-most T-point
          latitude (69.85° on DINO R1), NOT the nominal truncation
          ``cfg.lat_max_deg`` (70°).
        * ``t_bot`` / ``s_bot`` = ``MINVAL`` of the horizontally-uniform
          profile over the **wet** 3-D field. On a full-step (``ln_zco``)
          grid whose deepest reference level is globally DRY, this is the
          value at the deepest *wet* level, NOT ``T_1d[-1]`` (the deepest
          *reference* level).

        The pure ``(lat, z)`` formula cannot see the ``tmask``/``gphit``, so
        the NEMO-fidelity caller passes these three scalars (computed once
        from the mesh). Defaults (``None``) reproduce the standalone-recipe
        behaviour BYTE-IDENTICALLY (``cfg.lat_max_deg`` / ``T_1d[-1]`` /
        ``S_1d[-1]``).

    Returns
    -------
    T : array, shape (*lat_deg.shape, n_levels)
        Initial conservative temperature [°C].
    S : array, shape (*lat_deg.shape, n_levels)
        Initial absolute salinity [g/kg].
    """
    if cfg is None:
        cfg = DINOConfig()

    lat_deg = jnp.asarray(lat_deg)
    z_full_ref = jnp.asarray(z_full_ref)
    z_pos = -z_full_ref  # legoESM uses z negative below surface; the
                         # Zenodo formulas use depth positive down.

    T_1d = dino_T_profile_1d(z_pos)
    S_1d = dino_S_profile_1d(z_pos)

    # Bottom values (deepest cell-center). For the default DINO config
    # (H_deep=4000 m, 36 levels), these are T_bot ≈ 3.9°C, S_bot ≈ 35.12.
    # NEMO takes MINVAL over the wet 3-D field instead (see docstring); the
    # caller supplies t_bot/s_bot when matching NEMO bit-for-bit.
    T_bot = T_1d[-1] if t_bot is None else jnp.asarray(t_bot, dtype=T_1d.dtype)
    S_bot = S_1d[-1] if s_bot is None else jnp.asarray(s_bot, dtype=S_1d.dtype)

    # Meridional gradient factor (eq D4-D5; matches Zenodo case 4).
    # NEMO uses MAXVAL(gphit) (northernmost T-point); the pure formula
    # defaults to the nominal truncation cfg.lat_max_deg.
    phi_max = cfg.lat_max_deg if phi_max_deg is None else phi_max_deg
    factor = (phi_max - jnp.abs(lat_deg)) / phi_max  # 1 at equator, 0 at poles

    # Broadcast: factor has shape lat_deg.shape; profiles have shape (n_levels,)
    factor_b = factor[..., None]
    T = (T_1d - T_bot) * factor_b + T_bot  # shape (*lat_deg.shape, n_levels)
    S = (S_1d - S_bot) * factor_b + S_bot

    return T, S


# ---------------------------------------------------------------------
# Phase 2E — Vertical grid (Appendix C, eq C3)
# ---------------------------------------------------------------------

def create_dino_z_star(cfg: DINOConfig | None = None) -> OceanZStarCoordinate:
    """36-level Lévy 2010 stretched z* grid for DINO (Appendix C).

    Thin wrapper around ``legoesm.ocean.vertical.create_levy_stretched_z_star``
    that supplies DINO's parameter values. Top layer thickness ≈ 10 m;
    bottom layer ~454 m; surface interface = 0; bottom interface = -4000 m.
    """
    if cfg is None:
        cfg = DINOConfig()
    return create_levy_stretched_z_star(
        n_levels=cfg.n_levels,
        H_max=cfg.H_deep,
        dz_min=cfg.dz_min,
        k_th=float(cfg.k_th),
        a_cr=cfg.a_cr,
    )


def dino_masked_zco_coordinate(z_ref, H_bowl):
    """NEMO ``zgr_msk_top_bot`` masked z-levels for the DINO bowl.

    Reproduces DINO_R1's ``ln_zco`` vertical grid: a cell (i,j,k) is wet
    iff its reference centre depth is above the bathymetry
    (``gdept(k) < H``, usrdef_zgr.F90:471-479), and every wet cell is a
    FULL cell — the column's effective depth snaps to the interface
    below the deepest wet centre.  Implemented as an
    ``OceanPartialCellCoordinate`` whose ``H_bathy`` input is that
    snapped interface depth, so ``h_partial ∈ {0, dz_ref}`` exactly and
    the Jacobian is 1 at η=0.

    Parameters
    ----------
    z_ref : OceanZStarCoordinate
        The 36-level Lévy reference grid (``create_dino_z_star``).
    H_bowl : array (n_lat, n_lon)
        Continuous bowl bathymetry [m, positive down]; <= 0 on land.

    Returns
    -------
    (coord, H_snap) : (OceanPartialCellCoordinate, jnp.ndarray)
        ``H_snap[i,j] = Σ_k h_partial[i,j,k]`` — pass it as the state's
        ``H_bathy`` so geometry and state agree.
    """
    from legoesm.ocean.vertical import create_partial_cell_coordinate

    abs_half = jnp.abs(jnp.asarray(z_ref.z_half_ref))       # (nlev+1,)
    # gdept(k) = the coordinate's own t-depths — ANALYTIC (mi96 zt=k+0.5)
    # when the ladder was built with analytic_t_depths=True; NEMO's wet
    # test uses pdept_1d, and midpoint surrogates put k_bot one level
    # too shallow wherever H falls between the midpoint and the analytic
    # centre (up to ~4.6 m apart on the DINO grid — codex r3 HIGH).
    centers = jnp.abs(jnp.asarray(z_ref.z_full_ref))        # (nlev,)
    H = jnp.asarray(H_bowl)
    # NEMO rule: wet iff gdept(k) < H  (strict; usrdef_zgr WHERE clause)
    n_wet = jnp.sum(centers[None, None, :] < H[..., None], axis=-1)
    H_snap = jnp.where(n_wet > 0, abs_half[n_wet], 0.0)
    coord = create_partial_cell_coordinate(z_ref, H_snap)
    return coord, H_snap


def dino_lat_lon_bowl(grid, cfg: DINOConfig | None = None):
    """Continuous DINO bowl bathymetry H(i,j) [m] on a Mercator grid.

    Single canonical construction (lon wrap to (-180,180] + meshgrid +
    :func:`dino_bathymetry`) shared by the state builder and the
    masked-zco coordinate builder.
    """
    if cfg is None:
        cfg = DINOConfig()
    lat_deg_1d = jnp.degrees(grid.lat)
    lon_deg_1d = jnp.degrees(grid.lon)
    lon_deg_1d = (lon_deg_1d + 180.0) % 360.0 - 180.0
    lon2d, lat2d = jnp.meshgrid(lon_deg_1d, lat_deg_1d, indexing="xy")
    return dino_bathymetry(lon2d, lat2d, cfg)


def dino_lat_lon_vertical(grid, cfg: DINOConfig | None = None):
    """Vertical coordinate for the lat-lon DINO per
    ``cfg.vertical_coordinate`` ("zstar" | "masked_zco")."""
    if cfg is None:
        cfg = DINOConfig()
    if cfg.nemo_faithful_grid:
        # 36 reference levels from NEMO's own e3t_0/gdept_0 wrapped in a
        # FULL-STEP staircase cut at NEMO's own per-column k_bot.  Level 36 is
        # NEMO's permanently dry dummy and stays dry here too.
        #
        # THE LADDER (#1728, round 61; measured by
        # scripts/validate/ocean_fidelity/dino_1226/nemo_dino_mesh_gate.py
        # section 4 and by spg_kt1_barotropic_ladder.py rung R0).  NEMO's DINO
        # carries TWO vertical ladders and this card used to run on the wrong
        # one.  usr_def_zgr calls zgr_sco_mi96 on a FLAT column (zflat = zHmax
        # = 4000 m, usrdef_zgr.F90:107-118), so the 3-D e3t_0 it returns is
        # horizontally UNIFORM -- the column-to-column spread over the 342134
        # wet cells is exactly 0.0 at every level -- but it is NOT the 1-D
        # reference ladder e3t_1d.  The two agree for k = 1..25 and then part
        # company: e3t_0/e3t_1d = 0.979, 0.945, 0.924, 0.915, 0.919, 0.935,
        # 0.965, 1.009, 1.070, 1.148 at k = 26..35.  On the 1-D ladder the
        # layer thicknesses differed from NEMO's by up to 70.4 m on 94134 of
        # 342134 wet cells and the u-face column depth by up to 104.2 m (4.0%)
        # on a quarter of the wet faces.
        #
        # The domain below now stands on NEMO's own ladder: the bridge call in
        # _nemo_faithful_dino_domain pins e3t_mode="both".
        if cfg.vertical_coordinate != "masked_zco":
            raise ValueError(
                "nemo_faithful_grid=True builds a masked full-step staircase "
                f"and needs vertical_coordinate='masked_zco'; got "
                f"{cfg.vertical_coordinate!r}.")
        return nemo_faithful_dino_domain().z_coord
    z_ref = create_dino_z_star(cfg)
    if cfg.vertical_coordinate == "zstar":
        return z_ref
    if cfg.vertical_coordinate == "masked_zco":
        # NEMO DINO_R1 ladder: jpk = cfg.n_levels counts INTERFACE
        # indices (level jpk is a permanently-masked dummy), so the wet
        # cell count is n_levels-1 = 35, and the t-depths are ANALYTIC
        # (mi96_1d zt = k+0.5) — verified against the reference run's
        # deptht to 1.5e-4 m (float32 file storage).  The legacy
        # "zstar" path keeps the historical 36-cell midpoint ladder.
        z_nemo = create_levy_stretched_z_star(
            n_levels=cfg.n_levels - 1,
            H_max=cfg.H_deep,
            dz_min=cfg.dz_min,
            k_th=float(cfg.k_th),
            a_cr=cfg.a_cr,
            analytic_t_depths=True,
        )
        coord, _H_snap = dino_masked_zco_coordinate(
            z_nemo, dino_lat_lon_bowl(grid, cfg))
        return coord
    raise ValueError(
        f"unknown DINOConfig.vertical_coordinate "
        f"{cfg.vertical_coordinate!r}; expected 'zstar' or 'masked_zco'")


# ---------------------------------------------------------------------
# Phase 3 — MPAS regional mesh wiring (partial-periodic via land mask)
#
# DINO has closed walls at lon = lon_west and lon = lon_east everywhere
# EXCEPT in the channel band (−65 to −45°S). The regional Voronoi mesh
# supports `periodic_x=True` (full re-entrant) and `periodic_x=False`
# (closed everywhere), but not partial periodicity.
#
# Solution: use `periodic_x=True` so the mesh wraps east-west, then
# mark cells in a thin strip near the periodic seam as LAND wherever
# the latitude is outside the channel band. This creates a wall along
# the seam everywhere except in the channel — exactly the DINO
# topology.
# ---------------------------------------------------------------------

def dino_mpas_land_mask(
    mesh,
    cfg: DINOConfig | None = None,
    seam_strip_width_deg: float | None = None,
):
    """Per-cell land mask for a DINO MPAS regional mesh.

    Thin wrapper around ``partial_periodic_seam_wall_mpas`` (which
    provides the general partial-periodic seam-wall pattern) combined
    with a lat-band buffer mask for cells outside ±lat_max_deg.

    Parameters
    ----------
    mesh : VoronoiMesh
    cfg : DINOConfig, optional
    seam_strip_width_deg : float, optional
        See ``partial_periodic_seam_wall_mpas``.

    Returns
    -------
    land_mask : jax array, shape (nCells,)
        1.0 = ocean, 0.0 = land.
    """
    from legoesm.ocean.init_mpas import partial_periodic_seam_wall_mpas

    if cfg is None:
        cfg = DINOConfig()

    # Source 1: buffer cells outside lat band [-lat_max_deg, lat_max_deg]
    lat_deg = jnp.degrees(mesh.latCell)
    in_lat_band = (
        (lat_deg >= -cfg.lat_max_deg) & (lat_deg <= cfg.lat_max_deg)
    ).astype(jnp.float32)

    # Source 2: seam wall outside channel band (general helper)
    return partial_periodic_seam_wall_mpas(
        mesh,
        open_lat_south_deg=cfg.channel_lat_south_deg,
        open_lat_north_deg=cfg.channel_lat_north_deg,
        seam_lon_deg=cfg.lon_west_deg,
        seam_strip_width_deg=seam_strip_width_deg,
        base_mask=in_lat_band,
    )


def dino_mpas_initial_state_arrays(
    mesh,
    z_coord: OceanZStarCoordinate,
    cfg: DINOConfig | None = None,
    seam_strip_width_deg: float | None = None,
):
    """Build (T, S, H_bathy, land_mask) for a DINO MPAS regional mesh.

    Convenience that combines land mask (Phase 3), bathymetry (Phase
    2B), and initial T/S (Phase 2D) for the MPAS path. Does not yet
    construct the full ``MPASOceanState`` — that wiring lives in
    Phase 2F.

    Parameters
    ----------
    mesh : VoronoiMesh
    z_coord : OceanZStarCoordinate
    cfg : DINOConfig, optional
    seam_strip_width_deg : float, optional

    Returns
    -------
    T : jax array, shape (nCells, n_levels)
    S : jax array, shape (nCells, n_levels)
    H_bathy : jax array, shape (nCells,)
    land_mask : jax array, shape (nCells,)
    """
    if cfg is None:
        cfg = DINOConfig()

    land_mask = dino_mpas_land_mask(
        mesh, cfg=cfg, seam_strip_width_deg=seam_strip_width_deg,
    )

    # Mesh lonCell is in [0, 2π); wrap to (-180, 180]
    lon_deg = (jnp.degrees(mesh.lonCell) + 180.0) % 360.0 - 180.0
    lat_deg = jnp.degrees(mesh.latCell)

    H_bathy = dino_bathymetry(lon_deg, lat_deg, cfg)
    # Land cells: set H_bathy to 0 so dynamics doesn't try to use them
    H_bathy = jnp.where(land_mask > 0.5, H_bathy, 0.0)

    T, S = dino_initial_T_S(lat_deg, z_coord.z_full_ref, cfg)
    # Mask T, S on land
    mask3d = land_mask[:, None]
    T = jnp.where(mask3d > 0.5, T, 0.0)
    S = jnp.where(mask3d > 0.5, S, 0.0)

    return T, S, H_bathy, land_mask


# ---------------------------------------------------------------------
# Phase 1B + 2F — Lat-lon (Mercator) path. Phase 1B is essentially
# free in legoESM: setting LatLonCGridOceanConfig.A_h_lat_scaling=True
# applies the cos(lat) per-row factor the paper requires, because on
# the Mercator grid dx(j) = R·cos(φ(j))·Δλ and DINO's
# A_h(j) = 0.5·U_M·dx(j) = (0.5·U_M·R·Δλ)·cos(φ(j)).
# ---------------------------------------------------------------------

# NEMO DINO R1 exact grid, TRUE FRAME.  NEMO 5.0.2's DINO domain is 52 zonal
# T-cells x 199 meridional rows: usr_def_nam derives jpi = (rn_lam_max -
# rn_lam_min)/rn_e1_deg + 2 = 52 and jpj = nn_jeq_s - nn_jeq_n + 1 = 199
# (usrdef_nam.F90:141-155; confirmed by RUN_TRAJ/ocean.output:39-40, and by the
# haloless mesh_mask.nc's own 52x199 dimensions).  T-centres run lon
# -0.5..50.5 and the U-faces 0..51; the equator is ON a T-point (row 100 of
# 199).  A run log's jpiglo=56 / jpjglo=203 are these plus 2*nn_hls.
#
# UNTIL 2026-09-08 THESE READ 48/195 AND FACES [1,49] -- the halo-strip-era
# frame, from before #1313 established that NEMO 5 writes mesh_mask WITHOUT
# halos.  Every certified DINO twin has run on the true frame (via the bridged
# mesh); only this standalone path had not, so a standalone run and a twin run
# were not the same experiment.
_NEMO_DINO_NLON = 52
_NEMO_DINO_NLAT = 199
_NEMO_DINO_LON_WEST = 0.0    # westernmost U-face = zgr_get_boundaries pminlam
_NEMO_DINO_LON_EAST = 51.0   # easternmost  U-face = zgr_get_boundaries pmaxlam


def nemo_faithful_dino_config(base: DINOConfig | None = None) -> DINOConfig:
    """A DINOConfig on NEMO's exact DINO R1 grid frame (opt-in, mesh-verified).

    Sets ``nemo_faithful_grid`` and co-sets everything that has to move with
    it: the basin walls (``lon_west_deg``/``lon_east_deg``) and the Drake sill
    anchor (``sill_lon_m_deg``, anchored at the western wall) to NEMO's
    [0°, 51°] frame, and ``vertical_coordinate`` to ``"masked_zco"`` because
    NEMO's DINO is ``ln_zco`` full-step. Use this instead of flipping
    ``nemo_faithful_grid`` alone, which would leave the bathymetry in the
    legoESM [-50°, 0°] frame and mark the whole grid as land. It also pins
    ``omega`` and ``metric_convention`` to NEMO's, which the mesh already
    uses; ``dino_lat_lon_grid`` raises rather than let a card disagree with
    the geometry it is handed.
    """
    import dataclasses
    base = base if base is not None else DINOConfig()
    return dataclasses.replace(
        base,
        nemo_faithful_grid=True,
        lon_west_deg=_NEMO_DINO_LON_WEST,
        lon_east_deg=_NEMO_DINO_LON_EAST,
        sill_lon_m_deg=_NEMO_DINO_LON_WEST,
        vertical_coordinate="masked_zco",
        # NEMO's OWN planet.  A bare DINOConfig carries legoesm.constants.Omega,
        # a four-significant-figure rounding 1.58e-05 relative away, and the
        # mesh this path builds is NEMO's -- so leaving it would put the config
        # side and the geometry side on two different Earths (the exact split
        # #1455 found in the bridge lane).  Every shipped DINO card already
        # sets this value; the co-set is for the bare `--nemo-faithful-grid`.
        omega=_NEMO_CONSTANTS.Omega,
        # NEMO's closed-form isotropic Mercator metric (pe1t == pe2t,
        # usr_def_hgr.F90:111-119) is what the transcribed mesh reproduces.
        metric_convention="nemo_isotropic",
    )


def nemo_faithful_dino_domain():
    """See :func:`_nemo_faithful_dino_domain`; keyed on the precision policy.

    The cache MUST be keyed on the storage dtype: the bridge builds its arrays
    at whatever policy is live on the first call, and a bare ``lru_cache()``
    would then hand a float32 domain back to a caller that had since selected
    fp64 (or the reverse) -- silently, and with the two never comparable.
    """
    from legoesm.core.precision import get_policy
    return _nemo_faithful_dino_domain(get_policy().storage)


@_lru_cache(maxsize=4)
def _nemo_faithful_dino_domain(_storage_dtype):
    """NEMO's DINO domain (geometry, vertical coordinate, land mask), analytic.

    Builds NEMO's mesh from its own namelist with
    :func:`legoesm.ocean.fidelity.nemo_dino_mesh.nemo_dino_mesh` -- no NEMO
    file is read -- and then hands it to the SAME bridge, with the SAME
    arguments (``periodic_i=True, full_step=True``), that the certified DINO
    twins use on the file-read mesh
    (``scripts/validate/ocean_fidelity/dino_1226/kamm_run5y_v3.py``).  Going
    through the bridge rather than re-deriving a geometry is the point: the
    re-entrant channel, the land ring, the full-step staircase and the
    face-mask conventions are then the certified ones by construction, not a
    second implementation that has to be kept in step.

    Cached on the precision policy's storage dtype: the MESH depends only on
    NEMO's fixed DINO R1 namelist, but the arrays the bridge builds from it are
    stored at the live policy, and the three driver entry points below each
    need the same one.

    Returns
    -------
    NemoBridgeOutput
        ``.geometry`` (LatLonCGridGeometry), ``.z_coord`` (full-step), and
        ``.land_mask`` (NEMO's surface ``tmask``).
    """
    import numpy as _np
    from legoesm.ocean.fidelity.nemo_dino_mesh import nemo_dino_mesh
    from legoesm.ocean.fidelity.nemo_io import NemoState
    from legoesm.ocean.fidelity.nemo_state_bridge import (
        bridge_nemo_to_legoesm_topo)

    # THIS DOMAIN CANNOT BE BUILT BELOW fp64, and the failure is worth naming
    # here rather than three frames down.  The mesh carries NEMO's gdept_0 and
    # e3w_0, whose `mesh_reference` identity (gdept_0[k] - gdept_0[k-1] ==
    # e3w_0[k]) holds EXACTLY in fp64 -- measured 0.0 over the whole 36-level
    # ladder -- and misses by 1.2e-4 m once the arrays are cast to float32, so
    # `create_z_star_from_thicknesses` refuses.  Rule 1c says an oracle
    # comparison runs fp64 anyway; `run_dino.py` already forces it for every
    # NEMO-fidelity run.
    if _storage_dtype is not _np.float64 and _storage_dtype.__name__ != "float64":
        raise ValueError(
            "the NEMO-faithful DINO domain requires the fp64 precision policy "
            f"(storage is {_storage_dtype.__name__}). JAX_ENABLE_X64=1 is NOT "
            "enough -- call legoesm.core.precision.set_policy("
            "PrecisionPolicy.fp64()) before building it. run_dino.py does "
            "this for you on every NEMO-fidelity run.")

    g = nemo_dino_mesh()
    # The bridge carries a prognostic state across as well; this path starts
    # FROM REST and dino_lat_lon_state replaces T/S/u/v/eta wholesale, so a
    # zero state is both sufficient and honest here.  (Passing the analytic
    # ICs instead would build them twice, in two conventions.)
    z = _np.zeros(g.tmask.shape, dtype=_np.float64)
    rest = NemoState(T=z, S=z, u=z, v=z,
                     ssh=_np.zeros(g.tmask.shape[:2], dtype=_np.float64),
                     rhd=None)
    return bridge_nemo_to_legoesm_topo(
        g, rest, periodic_i=True, full_step=True,
        # THE LADDER NEMO ACTUALLY INTEGRATES WITH (#1728, decision 27).
        # DINO is compiled `key_qco key_vco_3d` (cfgs/DINO/cpp_DINO.fcm:1), and
        # under key_vco_3d every reference scale factor in NEMO's source IS the
        # 3-D array -- `#define E3t_0(i,j,k) e3t_3d(i,j,k)`, `#define
        # DEPt_0(i,j,k) gdept_3d(i,j,k)` (domzgr_substitute.h90:102-119).  The
        # 1-D ladder e3t_1d is reachable only under key_vco_1d (:72-87), which
        # DINO does not define.  Passing the mode as a LITERAL rather than
        # leaving it to the bridge's `LEGOESM_NEMO_E3T` default is deliberate:
        # this card cannot be put back on a grid NEMO does not have.  The
        # certified twin resolves the same choice the same way
        # (kamm_twin_90d.resolve_ladder_mode).
        e3t_mode="both",
        # The certified twin passes this whenever the card selects NEMO's
        # literal TKE penetration profile (kamm_twin_90d.py:1311), because
        # that profile is htau = max(0.5, min(30, 45|sin(lat)|)) in DEGREES
        # and reconstructing degrees from the radians geometry is too lossy
        # for it.  Every card this builder serves selects it, and without the
        # degrees the run ABORTS at step 1 ("requires native T-point degree
        # latitudes ... grid.native_lat_T_deg is None") -- so the standalone
        # path has to hand the bridge what the twin hands it, or it is not
        # the same experiment and does not run at all.
        carry_native_lat_deg=True)


def dino_lat_lon_grid(cfg: DINOConfig | None = None, n_lon: int = 50):
    """Build a Mercator lat-lon grid covering the DINO basin.

    Wraps ``legoesm.grids.latlon.create_mercator_grid`` with the
    DINO-specific domain (lon ∈ [-50°, 0°], lat ∈ [-70°, 70°]).
    Default ``n_lon = 50`` gives 1° equatorial cells — paper R1.

    ``cfg.nemo_faithful_grid`` (opt-in) instead builds NEMO's EXACT DINO R1
    mesh — 52×199, equator on a T-point, U-faces [0°, 51°] — so a standalone
    run matches NEMO cell-for-cell (the ``n_lon`` argument is then ignored) and
    returns the C-grid GEOMETRY rather than a raw ``LatLonGrid``. The
    bathymetry lon frame and the vertical coordinate must be NEMO's; build the
    config via :func:`nemo_faithful_dino_config` (this raises otherwise).
    """
    from legoesm.grids.latlon import create_mercator_grid

    if cfg is None:
        cfg = DINOConfig()

    if cfg.nemo_faithful_grid:
        # The bathymetry (dino_bathymetry) and the surface forcing read
        # lon_west/lon_east; if they are not NEMO's [0,51] frame the grid lons
        # fall outside the basin and every cell is masked land. Fail loudly
        # rather than silently produce a dead domain — the coupled fields come
        # from nemo_faithful_dino_config.
        if (cfg.lon_west_deg, cfg.lon_east_deg) != (
                _NEMO_DINO_LON_WEST, _NEMO_DINO_LON_EAST):
            raise ValueError(
                f"nemo_faithful_grid=True requires the NEMO "
                f"[{_NEMO_DINO_LON_WEST:g},{_NEMO_DINO_LON_EAST:g}] longitude "
                f"frame, got lon_west={cfg.lon_west_deg}, "
                f"lon_east={cfg.lon_east_deg}. Build the config with "
                "nemo_faithful_dino_config() so the bathymetry frame + sill "
                "anchor are co-set."
            )
        br = nemo_faithful_dino_domain()
        geom = br.geometry
        # The mesh comes from NEMO's namelist, not from cfg, so a cfg field
        # that WOULD have shaped the old create_mercator_grid call must be
        # checked rather than silently dropped: agreeing today is not the same
        # as being wired.  (All three agree for the shipped cards; a
        # disagreement means the card is asking for a grid this path cannot
        # build.)
        if (geom.n_lat, geom.n_lon) != (_NEMO_DINO_NLAT, _NEMO_DINO_NLON):
            raise ValueError(
                f"NEMO DINO mesh is {geom.n_lat}x{geom.n_lon}, expected "
                f"{_NEMO_DINO_NLAT}x{_NEMO_DINO_NLON}.")
        if float(geom.omega) != float(cfg.omega):
            raise ValueError(
                f"nemo_faithful_grid builds Coriolis on NEMO's own rotation "
                f"rate {float(geom.omega)!r}; the card asks for "
                f"{float(cfg.omega)!r}. Set DINOConfig.omega to NEMO's "
                "(legoesm.core.ocean_constants.NEMO_OMEGA).")
        if cfg.metric_convention != "nemo_isotropic":
            raise ValueError(
                "nemo_faithful_grid reproduces NEMO's own isotropic Mercator "
                "metric (e1t == e2t); the card asks for metric_convention="
                f"{cfg.metric_convention!r}.")
        # Returns the C-grid GEOMETRY (not a raw LatLonGrid): it is built from
        # NEMO's own cell/face latitudes rather than re-derived, which is what
        # makes it bit-exact, and it is the same object the certified twin
        # steps on.  Every downstream DINO builder already accepts a geometry
        # (the twin passes one), and the model constructor takes either.
        return geom

    return create_mercator_grid(
        n_lon=n_lon,
        lat_max_deg=cfg.lat_max_deg,
        lon_west_deg=cfg.lon_west_deg,
        lon_east_deg=cfg.lon_east_deg,
        omega=cfg.omega,
        metric_convention=cfg.metric_convention,
    )


def _nemo_dino_domain_for(grid, z_coord, land_mask, cfg):
    """NEMO's DINO mesh when this run IS the DINO experiment, else None.

    The initial state has to follow the DOMAIN, not a config flag.  A run on
    NEMO's 52x199x36 DINO frame, with NEMO's own surface ``tmask``, IS the
    DINO experiment, and its initial condition is ``usr_def_istate``'s --
    whether it got there through ``run_dino.py --nemo-faithful-grid`` or
    through the bridge that reads ``mesh_mask.nc``.  Keying on
    ``cfg.nemo_faithful_grid`` instead would have left the four from-rest
    twin screens (dino_90d_screen, dino_year_screen, dino_year_screen_
    fullframe, box_budget_run) on the paper profile, because no recipe sets
    that flag -- only the CLI and the committed YAML card do.

    All three parts are CHECKED, not assumed: the horizontal frame and its
    latitudes (:func:`_nemo_dino_source_lat_deg`, which raises rather than
    guess), the level count, and the surface land mask cell-for-cell.  Any
    other grid keeps the paper profile, byte-identically.
    """
    from legoesm.ocean.fidelity.nemo_dino_mesh import (
        nemo_dino_domain_size, nemo_dino_mesh)
    from legoesm.ocean.fidelity.nemo_state_bridge import (
        effective_vertical_scale_factors)

    if land_mask is None:
        return None
    # THE CARD HAS TO BE A NEMO CARD TOO.  The geometry alone is not enough: a
    # veros / mitgcm / oceananigans cross-model card run on the bridged 199x52
    # frame is deliberately comparing OTHER models on NEMO's domain, and must
    # keep the paper profile.  Both of these are the card's own existing
    # declarations, not a new switch -- only nemo_dino_kamm and
    # nemo_dino_kamm_mlf select the literal NEMO forcing, and
    # nemo_faithful_dino_config is what the CLI and the committed YAML set.
    if not (cfg.nemo_faithful_grid
            or cfg.dino_wind_profile_evaluation == "nemo_literal"):
        return None
    if _nemo_dino_source_lat_deg(grid) is None:
        return None
    _n_lon, _n_lat, jpk = nemo_dino_domain_size()
    if int(z_coord.n_levels) != jpk:
        return None
    g = nemo_dino_mesh()
    # The VERTICAL LADDER, not just the level count: NEMO's initial profile is
    # evaluated at NEMO's gdept_0, so a run whose cells are a different size is
    # a different experiment even at the same n_levels (a reviewer halved
    # z_full_ref -- 4000 m to 2000 m -- and got a bit-identical T back).
    #
    # NEMO's DINO carries TWO ladders and BOTH are its own (#1728): the 1-D
    # reference e3t_1d, and the 3-D e3t_0 the run actually integrates
    # (key_vco_3d, domzgr_substitute.h90:102).  They part company below k=25
    # by up to 70.4 m, which is 7000x this tolerance.  Testing only e3t_1d
    # made this a SILENT FALLBACK: the moment the card moved onto NEMO's own
    # thicknesses the test failed, this returned None, and the run quietly
    # swapped NEMO's initial state for the analytic paper profile -- measured
    # cost at step 1, T rms 5.0e-6 -> 1.6e-2 K against NEMO's kt=1, i.e. 127%
    # of NEMO's own first step.  Neither ladder is "the" ladder here; a run on
    # either is on NEMO's DINO frame, and a run on neither is not.
    dz = np.asarray(z_coord.dz_ref, dtype=np.float64).ravel()
    nemo_ladders = (g.e3t_1d,
                    effective_vertical_scale_factors(
                        g, np.asarray(g.tmask) > 0.5, mode="both")[0])
    if not any(dz.shape == np.shape(lad) and np.allclose(
            dz, lad, rtol=0.0, atol=_NEMO_DINO_LADDER_TOL_M)
            for lad in nemo_ladders):
        return None
    mask = np.asarray(land_mask)
    if mask.shape != g.tmask.shape[:2]:
        return None
    if not bool(np.array_equal(mask > 0.5, g.tmask[:, :, 0] > 0.5)):
        return None
    return g


def dino_lat_lon_initial_state_arrays(
    grid,
    z_coord: OceanZStarCoordinate,
    cfg: DINOConfig | None = None,
    land_mask_override: jnp.ndarray | None = None,
):
    """Build (T, S, H_bathy, land_mask) for a DINO Mercator grid.

    Combines Phase 2B bathymetry, Phase 2D ICs, and a Phase-3-style
    seam-wall land mask. The lat-lon C-grid uses periodic-X (jnp.roll)
    for longitude operators, so without a land-mask wall the basin
    would be re-entrant at every latitude. We mark the westernmost
    longitude column as land outside the channel band, replicating the
    MPAS approach.

    ``land_mask_override`` (opt-in) SUPPLIES the wet mask directly and
    skips the analytic seam wall — used by the NEMO-bridged comparison
    to make the domain i-periodic/re-entrant (``ln_Iperio=.true.``) with
    NEMO's own ``tmask`` surface (column j=0 stays WET where NEMO is
    wet, no interior land wall).  Default ``None`` = the analytic
    seam-wall mask (byte-identical for the standalone bowl recipes).

    Returns
    -------
    T : array (n_lat, n_lon, n_levels) [°C]
    S : array (n_lat, n_lon, n_levels) [g/kg]
    H_bathy : array (n_lat, n_lon) [m]
        The CONTINUOUS analytic bowl.  On a full-step (masked-zco / NEMO)
        coordinate this is NOT what the model carries: ``dino_lat_lon_state``
        replaces it with ``sum(h_partial)``, the level-snapped column depth,
        so that geometry and state agree at eta=0.  The two differ by up to
        432 m on the NEMO grid -- which is the quantisation of a continuous
        bowl onto 35 levels whose deepest is ~475 m thick, not an error.  The
        snapped value equals NEMO's own ``sum(tmask*e3t_1d)`` exactly.
    land_mask : array (n_lat, n_lon) (1=ocean, 0=land)
    """
    if cfg is None:
        cfg = DINOConfig()

    if land_mask_override is None and cfg.nemo_faithful_grid:
        # NEMO's own surface tmask (analytically transcribed): the domain is
        # i-periodic through the ACC channel band and walled elsewhere by REAL
        # land columns, plus the closed first/last row.  The analytic seam-wall
        # helper below encodes a DIFFERENT convention (one interior wall column,
        # no closed N/S rows) and would give a different domain -- which is
        # exactly the mismatch between the standalone path and every certified
        # twin that this branch removes.
        land_mask_override = nemo_faithful_dino_domain().land_mask

    lat_deg_1d = jnp.degrees(grid.lat)                        # (n_lat,)

    # Bathymetry (shared canonical construction)
    H_bathy = dino_lat_lon_bowl(grid, cfg)

    nemo_mesh = _nemo_dino_domain_for(
        grid, z_coord, land_mask_override, cfg)
    if nemo_mesh is not None:
        # NEMO's OWN initial state (usrdef_istate.F90:129-183, nn_initcase=4),
        # transcribed once in the module that already owns this mesh.
        #
        # The pure (lat, z) formula below cannot express it: NEMO evaluates
        # the profile at the 3-D ``gdept_0`` (which differs from this
        # coordinate's ``z_full_ref`` by up to 110 m), takes the meridional
        # blend's anchors from MAXVAL(gphit) = 69.8517 and from a MINVAL over
        # WET cells rather than from ``cfg.lat_max_deg`` = 70 and the deepest
        # REFERENCE level, and calls scalar libm ``tanh``.  Measured effect of
        # all three at day 0: 2.1e-2 K rms / 8.4e-2 K max, and 1.6e-3 psu rms
        # (issue #1729).
        from legoesm.ocean.fidelity.nemo_dino_mesh import nemo_dino_istate
        _T, _S = nemo_dino_istate(nemo_mesh)
        # The transcription is fp64 (it has to be, to be bit-exact); the STATE
        # is stored at whatever the run's coordinate is, exactly as the paper
        # branch below would be.  An oracle comparison sets the fp64 policy.
        _dt = jnp.asarray(z_coord.z_full_ref).dtype
        T = jnp.asarray(_T, dtype=_dt)
        S = jnp.asarray(_S, dtype=_dt)
    else:
        # ICs: T(lat, z), S(lat, z) — broadcast over longitude
        T_lat_z, S_lat_z = dino_initial_T_S(lat_deg_1d, z_coord.z_full_ref, cfg)
        T = jnp.broadcast_to(T_lat_z[:, None, :],
                             (grid.n_lat, grid.n_lon, z_coord.n_levels))
        S = jnp.broadcast_to(S_lat_z[:, None, :],
                             (grid.n_lat, grid.n_lon, z_coord.n_levels))

    if land_mask_override is not None:
        # i-periodic / re-entrant (NEMO ln_Iperio): the caller (the NEMO
        # bridge) supplies NEMO's own surface tmask, which is wet at the
        # zonal margins — no interior seam wall.  compute_face_masks
        # (inside rest_state_latlon_cgrid_ocean) derives periodic-
        # consistent u_mask via jnp.roll in lon; N/S stay walled.
        if land_mask_override.shape != (grid.n_lat, grid.n_lon):
            raise ValueError(
                f"land_mask_override shape {land_mask_override.shape} != "
                f"(n_lat, n_lon)=({grid.n_lat}, {grid.n_lon}); a mis-shaped "
                "mask would silently mis-broadcast against T/S/H_bathy."
            )
        land_mask = jnp.asarray(land_mask_override).astype(T.dtype)
    else:
        # Land mask: thin wrapper over the general lat-lon partial-
        # periodic seam-wall helper. Channel is open between
        # channel_lat_south_deg and channel_lat_north_deg.
        from legoesm.ocean.init_latlon_cgrid import (
            partial_periodic_seam_wall_latlon)
        land_mask = partial_periodic_seam_wall_latlon(
            grid,
            open_lat_south_deg=cfg.channel_lat_south_deg,
            open_lat_north_deg=cfg.channel_lat_north_deg,
            seam_column_index=0,
        ).astype(T.dtype)

    # Mask T, S on land (keep ocean values)
    mask3d = land_mask[..., None]
    T = jnp.where(mask3d > 0.5, T, 0.0)
    S = jnp.where(mask3d > 0.5, S, 0.0)
    H_bathy = jnp.where(land_mask > 0.5, H_bathy, 0.0)

    return T, S, H_bathy, land_mask


def dino_lat_lon_state(
    grid,
    z_coord: OceanZStarCoordinate,
    cfg: DINOConfig | None = None,
    land_mask_override=None,
):
    """Build a full ``LatLonCGridOceanState`` for DINO from rest with
    paper IC stratification + bathymetry + seam-wall land mask.

    ``land_mask_override`` (opt-in) makes the domain i-periodic/
    re-entrant (NEMO ``ln_Iperio``) by supplying NEMO's own surface
    ``tmask`` instead of the analytic seam wall — the fix for the
    spurious equatorial land wall that trapped the deep-equatorial jet.
    ``rest_state_latlon_cgrid_ocean`` recomputes u_mask/v_mask atomically
    from it (periodic in lon, walled N/S), avoiding the stale-face-mask
    leak footgun.  Default ``None`` = the analytic seam-wall mask
    (byte-identical for the standalone bowl recipes).

    Returns
    -------
    LatLonCGridOceanState
    """
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean

    if cfg is None:
        cfg = DINOConfig()

    T, S, H_bathy, land_mask = dino_lat_lon_initial_state_arrays(
        grid, z_coord, cfg, land_mask_override=land_mask_override,
    )

    # Masked z-levels (vertical_coordinate="masked_zco"): the state's
    # H_bathy must be the coordinate's SNAPPED full-cell depth
    # (Σ h_partial), not the continuous bowl — otherwise the Jacobian
    # (H_bathy vs Σ h_partial) is inconsistent at η=0.
    from legoesm.ocean.vertical import OceanPartialCellCoordinate
    if isinstance(z_coord, OceanPartialCellCoordinate):
        H_bathy = jnp.sum(z_coord.h_partial, axis=-1)

    # Build a base rest-state with our overrides, then replace T, S
    state = rest_state_latlon_cgrid_ocean(
        grid=grid,
        z_coord=z_coord,
        H_max=cfg.H_deep,
        land_mask_override=land_mask,
        H_bathy_override=H_bathy,
        # The card decides whether this run CARRIES NEMO's prognostic external
        # mode; a recipe that does not select it allocates no new state.
        nemo_prognostic_barotropic_velocity=cfg.nemo_prognostic_barotropic_state,
    )
    # Replace T, S with our lat-z structured ICs
    state = state._replace(
        T=Field(data=T, name="T", dims=state.T.dims, units=state.T.units),
        S=Field(data=S, name="S", dims=state.S.dims, units=state.S.units),
    )
    return state


def _dino_vertical_mixing_config(cfg: DINOConfig):
    """Shared DINO vertical-mixing config (used by both grid model-configs so
    the closure is identical across lat-lon and MPAS).

    ``cfg.vmix_scheme == "tke"`` selects the NEMO-style TKE closure the paper
    uses, configured with the paper's constant background visc/diff
    (``A_v_bg`` / ``K_v_bg``) and the convective ceiling (``K_conv``), with the
    depth-dependent Bryan-Lewis background switched OFF (``bg_diff_scale=0``) to
    match the paper's constant background. ``"kpp"`` keeps the prior KPP closure.
    Convective adjustment itself is handled by the enhanced-diffusion convection
    scheme (``K_conv``) on top, as in the paper.
    """
    from legoesm.ocean.physics.vertical_mixing.config import (
        CATKEConfig, KPPConfig, RichardsonVerticalMixingConfig, TKEConfig,
        VerticalMixingConfig,
    )
    if cfg.vmix_scheme == "tke":
        # prandtl_mode="constant" is REQUIRED for the paper background to take
        # effect: with the default "unit" mode kappaH_min is dead (the tracer
        # floor inherits kappaM_min) and kappaM_max is ignored. "constant" gives
        # K_H = max(kappaH_min, K_M / Prandtl_tke0) and applies the kappaM_max
        # ceiling, so K_v_bg (1.2e-5) and the convective ceiling (K_conv) are
        # honored. kappaM_min is the EFFECTIVE momentum-viscosity floor
        # (A_v_bg_effective = max(A_v_bg, tke_momentum_visc_bg) = 5e-4 by default
        # — the SW-corner stabilizer); the TRACER floor kappaH_min stays at the
        # paper K_v_bg (1.2e-5), and Prandtl_tke0 is a FIXED field (default 10,
        # the paper's 1.2e-4/1.2e-5 ratio) — NOT recomputed from the raised
        # momentum floor — so the thermocline mixing is unchanged. The TKE step
        # is fed N2 + shear_sq by the vertical-mixing integration.
        tke = TKEConfig(
            prandtl_mode="constant",
            kappaM_min=cfg.A_v_bg_effective, kappaH_min=cfg.K_v_bg,
            # T21: NEMO's tke_avn has NO avm ceiling. None (default) keeps
            # the prior BIT-IDENTICAL kappaM_max=K_conv; the kamm card sets
            # tke_kappaM_max=float('inf').
            kappaM_max=(cfg.K_conv if cfg.tke_kappaM_max is None
                       else cfg.tke_kappaM_max),
            bg_diff_scale=0.0,
            # NEMO zdftke consumes eosbn2's rn2 — "nemo_bn2" (else "insitu").
            n2_mode=cfg.tke_n2_mode,
            # NEMO zdftke closure-identity axes (see DINOConfig; defaults keep
            # the prior Mode-B/Veros behaviour, nemo_dino_kamm flips to NEMO).
            prognostic=cfg.tke_prognostic,
            tke_mxl_choice=cfg.tke_mxl_choice,
            surface_bc=cfg.tke_surface_bc,
            dissipation_discretization=cfg.tke_dissipation,
            kappa_convention=cfg.tke_kappa_convention,
            # NEMO zdftke surface terms — namelist_ref defaults (DINO's
            # namelist_cfg sets no &namzdf_tke overrides): ln_lc=T
            # (rn_lc=0.15), nn_etau=1 (rn_efr=0.05) and nn_htau=1 — the
            # LATITUDE penetration profile htau=max(0.5,min(30,45|sin(lat)|))
            # (zdftke.F90:870), NOT the constant 10 m (that is nn_htau=0).
            # The prior card ran constant10m: 3x-too-shallow sub-ML TKE at
            # mid/high lat -> A_v collapses below the ML at boundary/ridge
            # columns -> the east-wall mode balance breaks (#1226
            # mode-projection: lego implicit-friction f=-2e-8 vs NEMO
            # vtrd_zdf -1.07e-5). Coefficient-sweep live mismatch, now fixed.
            lc=True,
            etau_mode="below_ml",
            etau_htau_mode="latitude",
            # Phase-2 #1317 Tier A/C: closure-identity axes (see DINOConfig
            # docstrings above the field declarations).
            n2_before_advection=cfg.n2_before_advection,
            tke_surface_bc_level=cfg.tke_surface_bc_level,
            tke_buoyancy_sink=cfg.tke_buoyancy_sink,
            mxl_min=cfg.tke_mxl_min_m,
            nemo_derived_mxl_min=cfg.tke_nemo_derived_mxl_min,
            nemo_mxl0_rmxl_min_overwrite=cfg.tke_nemo_mxl0_rmxl_min_overwrite,
            nemo_mxl0_surface_tmask=cfg.tke_nemo_mxl0_surface_tmask,
            tke_dry_wmask=cfg.tke_dry_wmask,
            bottom_tke_bc=cfg.tke_bottom_bc,
            tke_shear_production=cfg.tke_shear_production,
            tke_shear_avm_weighting=cfg.tke_shear_avm_weighting,
            tke_preclosure_coeff_source=cfg.tke_preclosure_coeff_source,
            tke_matrix_evaluation=cfg.tke_matrix_evaluation,
            tke_solver_evaluation=cfg.tke_solver_evaluation,
            tke_etau_exponential_evaluation=(
                cfg.tke_etau_exponential_evaluation),
            tke_htau_evaluation=cfg.tke_htau_evaluation,
            tke_mxl_raw_evaluation=cfg.tke_mxl_raw_evaluation,
            tke_langmuir_evaluation=cfg.tke_langmuir_evaluation,
            tke_shear_evaluation_stage=cfg.tke_shear_evaluation_stage,
            tke_shear_metric_source=cfg.tke_shear_metric_source,
            tke_n2_time_level=cfg.tke_n2_time_level,
            tke_n2_evaluation_stage=cfg.tke_n2_evaluation_stage,
        )
        if cfg.tke_alpha is not None:
            # NEMO en self-diffusion uses 0.5·(avm[k+1]+avm[k]) (alpha_tke=1),
            # vs the Gaspar/Veros default 30. None ⇒ keep the TKEConfig default.
            tke = tke._replace(alpha_tke=cfg.tke_alpha)
        if cfg.tke_prandtl_ri:
            # NEMO nn_pdl=1: Ri-dependent inverse Prandtl. "nemo_ri" mode
            # with coeff=1/ri_cri reproduces NEMO's zri=rn2b*avm/(sh2+bshear),
            # pdlr=max(0.1,ri_cri/max(ri_cri,zri)), Pr=1/pdlr EXACTLY (Phase-2
            # #1317 T8 — "richardson" is VEROS's own Ri=N2/shear_sq formula,
            # missing NEMO's avm numerator factor; "nemo_ri" is the fix).
            # ri_cri is derived from the SAME c_eps/c_k the TKE closure uses,
            # so it auto-tracks a retuned dissipation ratio (NEMO 0.7/0.1 →
            # 2/9 → 4.5).
            ri_cri = 2.0 / (2.0 + tke.c_eps / tke.c_k)
            tke = tke._replace(
                prandtl_mode="nemo_ri", prandtl_ri_coeff=1.0 / ri_cri)
        return VerticalMixingConfig(
            scheme="tke", tke=tke,
            vmix_background_mode=cfg.vmix_background_mode,
        )
    if cfg.vmix_scheme == "kpp":
        return VerticalMixingConfig(
            scheme="kpp", kpp=KPPConfig(K_bg=cfg.K_v_bg, A_bg=cfg.A_v_bg),
        )
    if cfg.vmix_scheme == "constant":
        # Constant background vertical mixing (no boundary-layer scheme): the
        # model uses the config-level A_v_bg / K_v_bg directly. Used to UNIFY
        # the vertical mixing across grids identically (isolating the pure
        # discretization difference from any KPP-implementation difference).
        return VerticalMixingConfig(scheme="constant")
    if cfg.vmix_scheme == "richardson":
        # Pacanowski & Philander (1981) Richardson-number mixing — the closure
        # Oceananigans exposes as RiBasedVerticalDiffusivity. Diagnostic (no
        # prognostic state). Background floors anchored to the paper A_v_bg/K_v_bg
        # so the thermocline background matches the other cards.
        return VerticalMixingConfig(
            scheme="richardson",
            richardson=RichardsonVerticalMixingConfig(
                K_bg=cfg.K_v_bg, A_bg=cfg.A_v_bg_effective,
            ),
        )
    if cfg.vmix_scheme == "catke":
        # CATKE (Wagner et al. 2025) — Oceananigans' CATKEVerticalDiffusivity,
        # the canonical Oceananigans-DINO closure. PROGNOSTIC (like tke; the
        # lat-lon model carries its TKE state). Coefficients are the LES-
        # calibrated defaults; the model-level A_v/K_v supply the background.
        # NOTE: CATKE at 1° DINO is UNVERIFIED for multi-year stability — smoke-
        # gate before a long run; tke/kpp/richardson are fallbacks.
        return VerticalMixingConfig(scheme="catke", catke=CATKEConfig())
    raise ValueError(
        f"unknown DINOConfig.vmix_scheme {cfg.vmix_scheme!r}; expected "
        "'kpp', 'tke', 'constant', 'richardson' or 'catke'")


def _dino_barotropic_substeps(grid, cfg: DINOConfig) -> int:
    """n_barotropic_substeps, optionally from NEMO ln_bt_auto.

    ``barotropic_auto_cmax > 0``: nn_e = ceil(dt/cmax · max zcu) with
    ``zcu = sqrt(g·H·(1/e1² + 1/e2²))`` (dynspg_ts.F90:1223-1240),
    evaluated conservatively with the basin's deepest wet column and
    the smallest Mercator metrics (poleward rows).  Otherwise the
    configured ``n_barotropic_substeps`` is returned unchanged.
    """
    if cfg.barotropic_auto_cmax <= 0.0:
        return cfg.n_barotropic_substeps
    from legoesm import constants
    from legoesm.ocean.dynamics.barotropic_common import nemo_auto_substeps

    R = float(constants.R_earth)
    cos_min = float(jnp.min(jnp.cos(jnp.asarray(grid.lat))))
    e1_min = R * float(grid.dlon) * cos_min          # zonal, smallest row
    e2_min = R * float(jnp.min(jnp.asarray(grid.dlat))) \
        if hasattr(grid, "dlat") and jnp.ndim(grid.dlat) > 0 \
        else R * float(grid.dlat)
    inv_metric = 1.0 / e1_min ** 2 + 1.0 / e2_min ** 2
    return nemo_auto_substeps(
        cfg.dt, cfg.H_deep, inv_metric, float(constants.g),
        cmax=cfg.barotropic_auto_cmax)


def dino_lat_lon_model_config(
    grid,
    cfg: DINOConfig | None = None,
    physics: bool = True,
):
    """Build (LatLonCGridOceanConfig, OceanPhysicsConfig) for DINO.

    A_h is a SCALAR; the model multiplies it by ``cos(lat)`` per row
    when ``A_h_lat_scaling=True``. With the Mercator grid this exactly
    reproduces DINO's ``A_h(j) = 0.5·U_M·dx(j)``:

        A_h_base = 0.5 · U_M · R · Δλ_rad
        A_h(j)   = A_h_base · cos(φ(j))     [m²/s]

    Same logic for K_h with ``U_T``.
    """
    from legoesm.ocean.state import LatLonCGridOceanConfig

    if cfg is None:
        cfg = DINOConfig()

    R = grid.radius
    dlon_rad = grid.dlon
    A_h_base = 0.5 * cfg.U_M * R * dlon_rad
    K_h_base = 0.5 * cfg.U_T * R * dlon_rad

    # Quadratic-with-floor drag (MOM6 form): r = C_d * u_bg recovers
    # C_d*|u| at |u| >> u_bg.
    bottom_drag_r = cfg.C_d_bottom * cfg.bottom_drag_bg_velocity

    # Lat-lon C-grid GM/Redi is wired through LatLonCGridOceanConfig.gm_redi
    # (NOT OceanPhysicsConfig.lateral_mixing — that factory only supports
    # cubed-sphere). When Visbeck is enabled (always for DINO per the
    # Decisions Log), the kappa_GM/kappa_Redi fields are ignored at
    # runtime — anchored to ``cfg.visbeck_kappa_min`` so the static
    # value stays non-degenerate if the Visbeck path is ever mis-wired.
    from legoesm.ocean.physics.lateral_mixing.config import (
        GMRediConfig, VisbeckConfig,
    )
    if cfg.gm_kappa_scheme not in ("visbeck", "treguier"):
        raise ValueError(
            f"unknown DINOConfig.gm_kappa_scheme {cfg.gm_kappa_scheme!r}; "
            "expected 'visbeck' or 'treguier'")
    if cfg.gm_redi_slope_n2 not in ("adiabatic", "nemo_bn2"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_n2 "
            f"{cfg.gm_redi_slope_n2!r}; expected 'adiabatic' or 'nemo_bn2'")
    if cfg.gm_redi_slope_n2 == "nemo_bn2" and cfg.eos != "nemo_seos":
        # nemo_bn2 is written in terms of the S-EOS alpha/beta POLYNOMIAL, so
        # pairing it with another EOS would build the slopes from derivative
        # coefficients that do not match the density field the rest of the
        # tendency uses -- a silent physics mismatch, not a small error.
        raise ValueError(
            "DINOConfig.gm_redi_slope_n2='nemo_bn2' requires eos='nemo_seos' "
            f"(got eos={cfg.eos!r}): the NEMO bn2 uses the S-EOS alpha/beta "
            "polynomial, so any other EOS would give slopes inconsistent with "
            "the model's own density.")
    if cfg.gm_redi_slope_n2_evaluation not in (
            "recompute", "carried_step_entry"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_n2_evaluation "
            f"{cfg.gm_redi_slope_n2_evaluation!r}; expected 'recompute' or "
            "'carried_step_entry'")
    if (cfg.gm_redi_slope_n2_evaluation == "carried_step_entry"
            and cfg.gm_redi_slope_n2 != "nemo_bn2"):
        raise ValueError(
            "gm_redi_slope_n2_evaluation='carried_step_entry' requires "
            "gm_redi_slope_n2='nemo_bn2'")
    if cfg.gm_redi_slope_prd_geometry_stage not in ("current_step", "before_step"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_prd_geometry_stage "
            f"{cfg.gm_redi_slope_prd_geometry_stage!r}; expected 'current_step' "
            "or 'before_step'")
    if cfg.gm_redi_slope_prd_evaluation not in (
            "density_roundtrip", "nemo_literal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_prd_evaluation "
            f"{cfg.gm_redi_slope_prd_evaluation!r}; expected "
            "'density_roundtrip' or 'nemo_literal'")
    if (cfg.gm_redi_slope_prd_evaluation == "nemo_literal"
            and cfg.eos != "nemo_seos"):
        raise ValueError(
            "DINOConfig.gm_redi_slope_prd_evaluation='nemo_literal' requires "
            f"eos='nemo_seos' (got {cfg.eos!r})")
    if cfg.gm_redi_slope_metric_evaluation not in (
            "division", "nemo_reciprocal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_metric_evaluation "
            f"{cfg.gm_redi_slope_metric_evaluation!r}; expected 'division' "
            "or 'nemo_reciprocal'")
    if cfg.gm_redi_slope_face_thickness_evaluation not in (
            "static_face", "nemo_qco_live"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_face_thickness_evaluation "
            f"{cfg.gm_redi_slope_face_thickness_evaluation!r}; expected "
            "'static_face' or 'nemo_qco_live'")
    if cfg.gm_redi_flux_face_thickness_evaluation not in (
            "tpoint_jacobian", "nemo_qco_live"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_flux_face_thickness_evaluation "
            f"{cfg.gm_redi_flux_face_thickness_evaluation!r}; expected "
            "'tpoint_jacobian' or 'nemo_qco_live'")
    if cfg.gm_redi_divisor_thickness_evaluation not in (
            "reference_jacobian", "nemo_qco_live"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_divisor_thickness_evaluation "
            f"{cfg.gm_redi_divisor_thickness_evaluation!r}; expected "
            "'reference_jacobian' or 'nemo_qco_live'")
    if cfg.gm_redi_horizontal_evaluation not in (
            "cosine_scaled", "nemo_metric_literal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_horizontal_evaluation "
            f"{cfg.gm_redi_horizontal_evaluation!r}; expected "
            "'cosine_scaled' or 'nemo_metric_literal'")
    if cfg.gm_redi_vertical_skew_evaluation not in (
            "normalized_sums", "nemo_literal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_vertical_skew_evaluation "
            f"{cfg.gm_redi_vertical_skew_evaluation!r}; expected "
            "'normalized_sums' or 'nemo_literal'")
    if cfg.gm_redi_a33_evaluation not in (
            "normalized_square", "nemo_literal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_a33_evaluation "
            f"{cfg.gm_redi_a33_evaluation!r}; expected "
            "'normalized_square' or 'nemo_literal'")
    if cfg.gm_redi_w_slope_stage_evaluation not in (
            "redi_tuple", "nemo_post_slope_pair"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_w_slope_stage_evaluation "
            f"{cfg.gm_redi_w_slope_stage_evaluation!r}; expected "
            "'redi_tuple' or 'nemo_post_slope_pair'")
    if cfg.gm_redi_slope_depth_evaluation not in (
            "legacy_jacobian_t_surface", "nemo_qco_live_literal"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_slope_depth_evaluation "
            f"{cfg.gm_redi_slope_depth_evaluation!r}; expected "
            "'legacy_jacobian_t_surface' or 'nemo_qco_live_literal'")
    if cfg.gm_treguier_vertical_reduction_evaluation not in (
            "tree", "nemo_left"):
        raise ValueError(
            "unknown DINOConfig.gm_treguier_vertical_reduction_evaluation "
            f"{cfg.gm_treguier_vertical_reduction_evaluation!r}; expected "
            "'tree' or 'nemo_left'")
    if cfg.gm_treguier_sqrt_evaluation not in (
            "guarded_floor", "nemo_forward_exact"):
        raise ValueError(
            "unknown DINOConfig.gm_treguier_sqrt_evaluation "
            f"{cfg.gm_treguier_sqrt_evaluation!r}; expected "
            "'guarded_floor' or 'nemo_forward_exact'")
    if cfg.gm_redi_mld_criterion not in ("rho_c", "n2_integral"):
        raise ValueError(
            "unknown DINOConfig.gm_redi_mld_criterion "
            f"{cfg.gm_redi_mld_criterion!r}; expected 'rho_c' or 'n2_integral'")
    from legoesm.ocean.physics.lateral_mixing._gm_redi_common import (
        validate_treguier_cfg,
    )
    from legoesm.ocean.physics.lateral_mixing.config import TreguierConfig
    if cfg.lateral_tracer_mixing not in ("geopotential", "isoneutral"):
        raise ValueError(
            f"unknown DINOConfig.lateral_tracer_mixing "
            f"{cfg.lateral_tracer_mixing!r}; expected 'geopotential' or "
            "'isoneutral'")
    if cfg.lateral_tracer_mixing == "isoneutral":
        # NEMO ln_traldf_iso (+ ln_traldf_msc): Redi-ONLY iso-neutral
        # Laplacian.  kappa_Redi = aht = ½·U_T·Δx(φ) — the equator value
        # here, row-scaled by cos φ via kappa_redi_lat_scaling (the same
        # Mercator scaling A_h uses).  EIV stays a SEPARATE switch
        # (use_gm_redi): at R1 it is off, so kappa_GM=0 and both adaptive
        # κ diagnostics are disabled.  implicit_K33=True = the MSC
        # (vertical diagonal of the rotated operator solved backward-
        # Euler).  slope_density="neutral" builds slopes from locally-
        # referenced ∂ρ/∂T,∂ρ/∂S like NEMO's neutral slopes.
        # REMAINING DEVIATION (documented, audit row 8): NEMO caps the
        # SLOPE at rn_slpmax and ramps it inside the ML; our DM95 tanh
        # TAPERS kappa to zero around S_max instead.
        # Equator aht = ½·U_T·R·dλ = K_h_base (the SAME coefficient the
        # legacy iso-level K_h used); per-row cos φ applied by the model
        # via kappa_redi_lat_scaling.  With use_gm_redi=True this is the
        # full NEMO namtra_ldf + namtra_eiv combination (DINO R1 Kamm):
        # static isoneutral Redi aht=½·Ud·e1(φ) (nn_aht_ijk_t=20) PLUS the
        # Treguier-21 adaptive GM capped at aei0=½·Ue·Le — aht and aei are
        # INDEPENDENT fields in NEMO (ldftra.F90:290,332).
        gm_redi_cfg = GMRediConfig(
            # kappa_GM anchor is runtime-overridden by the enabled Treguier
            # diagnostic (same non-degenerate anchor as the legacy branch).
            kappa_GM=(cfg.visbeck_kappa_min if cfg.use_gm_redi else 0.0),
            kappa_Redi=float(K_h_base),
            kappa_redi_lat_scaling=True,
            S_max=cfg.redi_S_max,
            slope_scheme=cfg.gm_redi_slope_scheme,
            gm_bolus_advection=cfg.gm_bolus_advection,
            gm_bolus_kappa_face_average=cfg.gm_bolus_kappa_face_average,
            slope_density="neutral",
            slope_limit=cfg.redi_slope_limit,
            implicit_K33=True,
            # #1226: the explicit operator and the implicit K33 MUST share one
            # slope discretization.  With the default mode_b placement the
            # operator differences the single interface slope field while the
            # K33 getter built its diagonal from the 8-triad machinery — two
            # slope sets whose amplitudes differ O(35%), so the rotated
            # tensor's PSD condition (implicit S^2 >= explicit S^2, pointwise)
            # fails and the net vertical diffusivity goes NEGATIVE — the
            # kappa-scaled local tracer runaway (stable at kappa=200, T>38C
            # by day 90 at NEMO strength).  nemo_native uses ldfslp's four-
            # position slopes on BOTH sides (bit-identical arrays) with the
            # traldf_iso_a33 mask-normalized w-point kappa — NEMO's own
            # explicit/implicit split, transcribed.
            slope_positions="nemo_native",
            # ln_traldf_msc=T (the DINO namelist): NEMO's Method of
            # Stabilizing Correction — the explicit A33 remainder is bounded
            # by the 1/2 vertical-CFL limit and the implicit solve receives
            # the capped akz.  Without it the explicit off-diagonal terms at
            # NEMO-strength kappa exceed their stability limit: the 1-year
            # r1_exact screen ran away after day ~100 (T 27 -> 52 -> 90 C)
            # with msc off, matching the missing-MSC signature (#1226).
            msc_stabilize=True,
            mld_criterion=cfg.gm_redi_mld_criterion,
            slope_n2=cfg.gm_redi_slope_n2,
            slope_n2_evaluation=cfg.gm_redi_slope_n2_evaluation,
            slope_prd_geometry_stage=cfg.gm_redi_slope_prd_geometry_stage,
            slope_prd_evaluation=cfg.gm_redi_slope_prd_evaluation,
            slope_metric_evaluation=cfg.gm_redi_slope_metric_evaluation,
            slope_face_thickness_evaluation=(
                cfg.gm_redi_slope_face_thickness_evaluation),
            redi_flux_face_thickness_evaluation=(
                cfg.gm_redi_flux_face_thickness_evaluation),
            redi_divisor_thickness_evaluation=(
                cfg.gm_redi_divisor_thickness_evaluation),
            kappa_redi_horizontal_evaluation=(
                cfg.gm_redi_horizontal_evaluation),
            redi_vertical_skew_evaluation=(
                cfg.gm_redi_vertical_skew_evaluation),
            redi_a33_evaluation=cfg.gm_redi_a33_evaluation,
            redi_w_slope_stage_evaluation=(
                cfg.gm_redi_w_slope_stage_evaluation),
            kappa_redi_diffusive_velocity=cfg.U_T,
            slope_depth_evaluation=cfg.gm_redi_slope_depth_evaluation,
            treguier_vertical_reduction_evaluation=(
                cfg.gm_treguier_vertical_reduction_evaluation),
            treguier_sqrt_evaluation=cfg.gm_treguier_sqrt_evaluation,
            visbeck=VisbeckConfig(
                enabled=(cfg.use_gm_redi
                         and cfg.gm_kappa_scheme == "visbeck"),
                alpha=cfg.visbeck_alpha,
                kappa_min=cfg.visbeck_kappa_min,
                kappa_max=cfg.visbeck_kappa_max,
            ),
            treguier=TreguierConfig(
                enabled=(cfg.use_gm_redi
                         and cfg.gm_kappa_scheme == "treguier"),
                aei0=cfg.treguier_aei0,
            ),
        )
        # Fail at CONFIG BUILD, not on the first tendency: a non-finite or
        # non-positive --treguier-aei0 otherwise reaches the kernel and turns
        # the whole coefficient field into NaN mid-run.
        validate_treguier_cfg(gm_redi_cfg.treguier)
    else:
        gm_redi_cfg = GMRediConfig(
            # Placeholders; ignored at runtime because an adaptive κ is
            # enabled.  Anchored to visbeck_kappa_min so the static value
            # is non-degenerate if the adaptive path is ever mis-wired.
            kappa_GM=cfg.visbeck_kappa_min,
            kappa_Redi=cfg.visbeck_kappa_min,
            S_max=cfg.redi_S_max,
            slope_scheme=cfg.gm_redi_slope_scheme,
            gm_bolus_advection=cfg.gm_bolus_advection,
            gm_bolus_kappa_face_average=cfg.gm_bolus_kappa_face_average,
            mld_criterion=cfg.gm_redi_mld_criterion,
            slope_n2=cfg.gm_redi_slope_n2,
            slope_n2_evaluation=cfg.gm_redi_slope_n2_evaluation,
            slope_prd_geometry_stage=cfg.gm_redi_slope_prd_geometry_stage,
            slope_prd_evaluation=cfg.gm_redi_slope_prd_evaluation,
            slope_metric_evaluation=cfg.gm_redi_slope_metric_evaluation,
            slope_face_thickness_evaluation=(
                cfg.gm_redi_slope_face_thickness_evaluation),
            redi_flux_face_thickness_evaluation=(
                cfg.gm_redi_flux_face_thickness_evaluation),
            redi_divisor_thickness_evaluation=(
                cfg.gm_redi_divisor_thickness_evaluation),
            redi_vertical_skew_evaluation=(
                cfg.gm_redi_vertical_skew_evaluation),
            redi_a33_evaluation=cfg.gm_redi_a33_evaluation,
            redi_w_slope_stage_evaluation=(
                cfg.gm_redi_w_slope_stage_evaluation),
            slope_depth_evaluation=cfg.gm_redi_slope_depth_evaluation,
            treguier_vertical_reduction_evaluation=(
                cfg.gm_treguier_vertical_reduction_evaluation),
            treguier_sqrt_evaluation=cfg.gm_treguier_sqrt_evaluation,
            # Exactly ONE adaptive-κ diagnostic on (the GM/Redi dispatch
            # raises if both are enabled): "visbeck" (historical) or
            # "treguier" (the NEMO nn_aei_ijk_t=21 oracle scaling, cap
            # aei0 = rn_Ue·rn_Le).
            visbeck=VisbeckConfig(
                enabled=(cfg.gm_kappa_scheme == "visbeck"),
                alpha=cfg.visbeck_alpha,
                kappa_min=cfg.visbeck_kappa_min,
                kappa_max=cfg.visbeck_kappa_max,
            ),
            treguier=TreguierConfig(
                enabled=(cfg.gm_kappa_scheme == "treguier"),
                aei0=cfg.treguier_aei0,
            ),
        ) if cfg.use_gm_redi else None
    if gm_redi_cfg is not None:
        # Same config-build guard as the lat-lon branch above.
        validate_treguier_cfg(gm_redi_cfg.treguier)

    physics_cfg = None
    if physics:
        from legoesm.ocean.physics.combined import OceanPhysicsConfig
        from legoesm.ocean.physics.convection.config import (
            EnhancedDiffusionConfig, OceanConvectionConfig,
        )
        from legoesm.ocean.physics.lateral_mixing.config import (
            BiharmonicConfig,
            HarmonicConfig,
            LateralMixingConfig,
        )
        from legoesm.ocean.physics.shortwave_penetration import (
            ShortwavePenetrationConfig,
        )
        from legoesm.ocean.physics.surface_forcing.config import (
            SurfaceForcingConfig,
        )
        from legoesm.ocean.physics.bottom_drag.config import BottomDragConfig
        physics_cfg = OceanPhysicsConfig(
            vertical_mixing=_dino_vertical_mixing_config(cfg),
            # GM/Redi executes from the model config directly. Keep the two
            # newly selected literal-depth fields mirrored on this disabled
            # shadow so config ratchets cannot report contradictory surfaces;
            # scheme="none" means this copy remains behaviorally inert.
            lateral_mixing=LateralMixingConfig(
                scheme="none",
                # DECISION 75 (operator note BL addendum): stated, not
                # defaulted.  Both values are the ones main resolves to today and
                # both are inert on this card; a card's resolved configuration
                # must not depend on a library default.
                harmonic=HarmonicConfig(enforce_cfl=False),
                biharmonic=BiharmonicConfig(enforce_cfl=True),
                gm_redi=GMRediConfig(
                    slope_face_thickness_evaluation=(
                        cfg.gm_redi_slope_face_thickness_evaluation),
                    redi_flux_face_thickness_evaluation=(
                        cfg.gm_redi_flux_face_thickness_evaluation),
                    redi_divisor_thickness_evaluation=(
                        cfg.gm_redi_divisor_thickness_evaluation),
                    kappa_redi_horizontal_evaluation=(
                        cfg.gm_redi_horizontal_evaluation),
                    redi_vertical_skew_evaluation=(
                        cfg.gm_redi_vertical_skew_evaluation),
                    redi_a33_evaluation=cfg.gm_redi_a33_evaluation,
                    redi_w_slope_stage_evaluation=(
                        cfg.gm_redi_w_slope_stage_evaluation),
                    kappa_redi_diffusive_velocity=cfg.U_T,
                    slope_depth_evaluation=(
                        cfg.gm_redi_slope_depth_evaluation))),
            convection=OceanConvectionConfig(
                scheme="enhanced_diffusion",
                # NEMO nn_evdm=1: EVD on tracers AND momentum (nu_conv =
                # rn_evd = K_conv). Gated off under kpp (k_profiles rejects
                # the combination — KPP's interior convective viscosity would
                # double-count; NEMO pairs EVD with TKE). The MPAS builder
                # below keeps nu_conv=0 (tracer-only; edge-momentum
                # convective mixing needs a TRiSK reconstruction).
                enhanced_diffusion=EnhancedDiffusionConfig(
                    K_conv=cfg.K_conv,
                    nu_conv=(cfg.K_conv
                             if (cfg.evd_on_momentum
                                 and cfg.vmix_scheme != "kpp") else 0.0),
                    # NEMO zdfevd is a hard rn2<0 switch on adiabatic N^2; the
                    # nemo_paper recipe selects it (smooth default over-cools).
                    smooth_transition=cfg.convection_smooth_transition,
                    n2_mode=cfg.convection_n2_mode,
                    n2_threshold=cfg.convection_n2_threshold,
                    # Phase-2 #1317 T25: NEMO's two-time-level MIN(rn2,rn2b)
                    # trigger (zdfevd.F90:119). Only genuinely differs from
                    # the single-level trigger when n2_before_advection=True
                    # gives the "before" state real content.
                    two_level_trigger=cfg.convection_two_level_trigger,
                    # NEMO's rn2/rn2b time levels (stpmlf.F90:186-187) —
                    # both arms on the Nnn geometry.
                    evd_n2_time_level=cfg.convection_evd_n2_time_level,
                    # zdfevd REPLACES avt/avm where it fires; see the config
                    # field's note (decision 94).
                    evd_composition=cfg.convection_evd_composition,
                ),
            ),
            shortwave_penetration=ShortwavePenetrationConfig(
                water_type=cfg.jerlov_water_type,
            ),
            surface_forcing=SurfaceForcingConfig(scheme="none"),
            bottom_drag=BottomDragConfig(scheme="none"),  # use model-level
        )

    # rigid_lid is the Veros-faithful ACC streamfunction solver; a BARE flip of
    # barotropic_solver runs away (568 Sv → NaN) because the bottom-drag
    # depth-mean never reaches the streamfunction barotropic balance — that fold
    # (ocean_model_latlon_cgrid.py, F_slow += du_diss depth-mean) is gated on
    # tend.du_diss, which is produced ONLY under ab2_scope="advective". So when
    # rigid_lid is selected, apply the FULL coordinated stack (veros_acc_recipe.py:
    # ab2 outer + explicit_ab2 Coriolis + ab2_scope="advective" + dt_mom_ratio).
    # Validated: DINO rigid_lid then spins up STABLY (7→31 Sv/180 d, still rising).
    # Momentum / Coriolis / integrator scheme identity — the L2 recipe axes.
    # Defaults reproduce the legoESM DINO stack (vector-invariant momentum,
    # Matsuno-split Coriolis, forward-Euler outer, total AB2 scope); the
    # mitgcm/oceananigans/veros cards override them via DINOConfig (DINO_RECIPES).
    # rigid_lid ALWAYS forces the coordinated Veros-faithful ab2 stack (the only
    # barotropic path whose Coriolis is AB2-consistent — see the field note), so
    # it wins last.
    _scheme = dict(
        momentum_advection=cfg.momentum_advection,
        momentum_flux_scheme=cfg.momentum_flux_scheme,
        vertical_momentum_scheme=cfg.vertical_momentum_scheme,
        zad_bottom_face_mask=cfg.zad_bottom_face_mask,
        zad_qco_evaluation=cfg.zad_qco_evaluation,
        nemo_first_wzv_after_ssh=cfg.nemo_first_wzv_after_ssh,
        wzv_call2_evaluation=cfg.wzv_call2_evaluation,
        coriolis_scheme=cfg.coriolis_scheme,
        outer_integrator=cfg.outer_integrator,
        vorticity_scheme=cfg.vorticity_scheme,
        een_q_boundary=cfg.een_q_boundary,
        een_e3f_scheme=cfg.een_e3f_scheme,
        een_metric_weighting=cfg.een_metric_weighting,
        asselin_gamma=cfg.asselin_gamma,
        tracer_combine=cfg.tracer_combine,
        fix_eta_drift=cfg.fix_eta_drift,
        ab2_scope=cfg.ab2_scope,
        # Routed into config.barotropic by from_flat.  Required by the
        # oceananigans card (explicit_ab2 × implicit_cn): keeps the
        # barotropic-mode Coriolis AB2-extrapolated instead of forward-Euler
        # (see DINOConfig.barotropic_slow_forcing_ab2).
        barotropic_slow_forcing_ab2=cfg.barotropic_slow_forcing_ab2,
    )
    if cfg.barotropic_solver == "rigid_lid":
        _scheme.update(
            outer_integrator="ab2", coriolis_scheme="explicit_ab2",
            ab2_scope="advective", dt_mom_ratio=cfg.rigid_lid_dt_mom_ratio,
            # The rigid-lid streamfunction projection removes barotropic
            # inertial modes entirely (the FE-Coriolis hazard the flag cures
            # does not exist there), and the flag's validation rejects
            # ab2_scope="advective" — force it OFF under the coordinated
            # rigid-lid stack regardless of the recipe card.
            barotropic_slow_forcing_ab2=False,
        )

    model_cfg = LatLonCGridOceanConfig.from_flat(
        rho_0=cfg.rho_0,
        g=cfg.g,
        omega=cfg.omega,
        # The card's specific heat is named c_p; the ConstantsConfig field it
        # routes into is c_sw.  That ALIAS is why it was missed: the card set
        # NEMO's exact rcp (eosbn2.F90:1899) while every ConstantsConfig
        # consumer kept the legoesm.constants default -- a 5.3e-4 relative gap,
        # 10x the g one.  Inert on the current DINO gate (nothing in the
        # scheme="tke" k_profiles body reads c_sw when physics surface_forcing
        # is "none"), live the moment the surface-buoyancy-flux path is
        # enabled (k_profiles.py:431 / ocean_pe_latlon_cgrid.py's c_sw import).
        c_sw=cfg.c_p,
        # #1226: T/u-face metric convention (see DINOConfig.metric_convention
        # + LatLonCGridOceanConfig.metric_convention docstrings).
        metric_convention=cfg.metric_convention,
        # #1455 one-variable V-face Mercator ownership selector.
        vface_zonal_metric_evaluation=cfg.vface_zonal_metric_evaluation,
        # #1455: vertex-Coriolis placement (see the DINOConfig field).
        coriolis_placement=cfg.coriolis_placement,
        # NEMO dynzdf wind placement (see DINOConfig.surface_stress_implicit).
        surface_stress_implicit=cfg.surface_stress_implicit,
        # NEMO dynzdf composition (#1226; see DINOConfig field docstrings).
        zdf_drag_in_matrix=cfg.zdf_drag_in_matrix,
        zdf_baroclinic_only=cfg.zdf_baroclinic_only,
        zdf_implicit_solver_evaluation=cfg.zdf_implicit_solver_evaluation,
        barotropic_drag_substep=cfg.barotropic_drag_substep,
        # NEMO ln_bt_fw=.FALSE. centred barotropic forcing (#1226 item 3;
        # see DINOConfig.barotropic_forcing_centred docstring).
        barotropic_forcing_centred=cfg.barotropic_forcing_centred,
        # NEMO dyn_cor_2D_init(Kmm) EEN coefficient seed (#1226 item 4; see
        # DINOConfig.barotropic_een_seed docstring).
        barotropic_een_seed=cfg.barotropic_een_seed,
        # NEMO dyn_spg_ts N6 momentum reconciliation target (dynspg_ts.F90:1170;
        # see DINOConfig.barotropic_reconcile_target docstring).
        barotropic_reconcile_target=cfg.barotropic_reconcile_target,
        # NEMO mlf_baro_corr, the after-level reconciliation (stpmlf.F90:
        # 754-765; see DINOConfig.barotropic_after_reconcile docstring).
        barotropic_after_reconcile=cfg.barotropic_after_reconcile,
        A_h=A_h_base,
        A_h_lat_scaling=True,         # cos(lat) per-row scaling — Phase 1B
        # Node 14: "nemo_div_curl" embeds ahmt/ahmf=½·rn_Uv·MAX(e1,e2) inside the
        # div/curl (ignores A_h_lat_scaling / eq-boost / floor, which stay OFF on
        # the faithful NEMO cards). Default "vector_laplacian" keeps the A_h·cos(φ)
        # scalar path byte-identical for every other recipe.
        lateral_viscosity_operator=cfg.lateral_viscosity_operator,
        lateral_viscosity_mask_levels=(
            "per_level" if cfg.lateral_viscosity_operator == "vector_laplacian"
            else "surface"),
        # #1455: e3-weighting of the nemo_div_curl div/curl (default "off",
        # bit-identical; the kamm card leaves this at "off" -- the
        # e3-weighted variant regressed the dyn_ldf gate rows in a
        # controlled A/B, see the card comment).
        lateral_viscosity_e3_weighting=cfg.lateral_viscosity_e3_weighting,
        K_h=(0.0 if cfg.lateral_tracer_mixing == "isoneutral"
             else K_h_base),   # iso-neutral replaces iso-level diffusion
        A_v=cfg.A_v_bg_effective,   # TKE: 4× floor at the SW-corner stabilizer
        K_v=cfg.K_v_bg,
        bottom_drag_r=bottom_drag_r,
        bottom_drag_bg_velocity=cfg.bottom_drag_bg_velocity,
        bottom_drag_bbl_thickness=cfg.bottom_drag_bbl_thickness,
        bottom_drag_scheme=cfg.bottom_drag_scheme,
        bottom_drag_cd0=cfg.C_d_bottom,
        n_barotropic_substeps=_dino_barotropic_substeps(grid, cfg),
        barotropic_solver=cfg.barotropic_solver,
        barotropic_implicit_theta_eta=cfg.barotropic_implicit_theta_eta,
        barotropic_time_filter=cfg.barotropic_time_filter,
        nemo_barotropic_filter_alpha=cfg.nemo_barotropic_filter_alpha,
        barotropic_coriolis=cfg.barotropic_coriolis,
        barotropic_coriolis_split=cfg.barotropic_coriolis_split,
        # BarotropicConfig fields (#1226; see the DINOConfig docstrings).
        # Routed by from_flat into config.barotropic.
        barotropic_diffusion_alpha=cfg.barotropic_diffusion_alpha,
        barotropic_face_depth=cfg.barotropic_face_depth,
        barotropic_continuity_evaluation=cfg.barotropic_continuity_evaluation,
        barotropic_transport_accumulation_evaluation=(
            cfg.barotropic_transport_accumulation_evaluation),
        barotropic_een_coefficient_evaluation=(
            cfg.barotropic_een_coefficient_evaluation),
        barotropic_seed_evaluation=cfg.barotropic_seed_evaluation,
        barotropic_pgf_evaluation=cfg.barotropic_pgf_evaluation,
        barotropic_seed_face_depth=cfg.barotropic_seed_face_depth,
        nemo_prognostic_barotropic_state=cfg.nemo_prognostic_barotropic_state,
        **_scheme,
        tracer_advection=cfg.tracer_advection,
        pgf_scheme=cfg.pgf_scheme,
        pgf_quadrature=cfg.pgf_quadrature,
        ke_gradient_scheme=cfg.ke_gradient_scheme,  # #263 Hollingsworth fix
        # MOM6-style stability protection (diagnosed 2026-05-14)
        A_h_floor=cfg.A_h_floor,
        A_h_eq_boost=cfg.A_h_eq_boost,
        A_h_eq_sigma_deg=cfg.A_h_eq_sigma_deg,
        gm_redi=gm_redi_cfg,           # lat-lon C-grid GM/Redi direct path
        physics=physics_cfg,
        eos=cfg.eos,                   # "wright" (default) | "nemo_seos" (paper)
        eos_depth=cfg.eos_depth,       # "insitu" (default) | "geometric" (nemo_paper)
    )
    # Return the config's OWN physics block, not the pre-routing local: the
    # flat g=/rho_0=/omega= kwargs above land in model_cfg.constants and
    # from_flat propagates that single set into model_cfg.physics. Returning
    # `physics_cfg` here would hand callers a pipeline still carrying the
    # ConstantsConfig DEFAULTS -- the exact silent divergence (the card's g
    # never reaching compute_N2 / KPP / TKE) this routing removes.
    return model_cfg, model_cfg.physics


def dino_mpas_state(
    mesh,
    z_coord: OceanZStarCoordinate,
    cfg: DINOConfig | None = None,
    seam_strip_width_deg: float | None = None,
):
    """Build a full MPASOceanState for DINO from rest with IC stratification.

    Wraps the (T, S, H_bathy, land_mask) arrays from
    ``dino_mpas_initial_state_arrays`` into Field objects matching the
    legoESM MPAS convention, with u = 0, η = 0, w = 0.

    Returns
    -------
    MPASOceanState
    """
    from legoesm.core.state import MPASOceanState

    if cfg is None:
        cfg = DINOConfig()

    T, S, H_bathy, land_mask = dino_mpas_initial_state_arrays(
        mesh, z_coord, cfg, seam_strip_width_deg=seam_strip_width_deg,
    )

    nlev = z_coord.n_levels
    nCells = mesh.nCells
    nEdges = mesh.nEdges
    dtype = T.dtype

    return seeded(MPASOceanState(
        u=Field(jnp.zeros((nEdges, nlev), dtype=dtype),
                "u", ("nEdges", "nlev"), "m/s"),
        T=Field(T, "T", ("nCells", "nlev"), "degC"),
        S=Field(S, "S", ("nCells", "nlev"), "PSU"),
        eta=Field(jnp.zeros(nCells, dtype=dtype),
                  "eta", ("nCells",), "m"),
        w=Field(jnp.zeros((nCells, nlev + 1), dtype=dtype),
                "w", ("nCells", "nlev+1"), "m/s"),
        H_bathy=Field(H_bathy, "H_bathy", ("nCells",), "m"),
        land_mask=Field(land_mask, "land_mask", ("nCells",), "1"),
        heat_residual=Field(jnp.zeros(nCells, dtype=dtype),
                            "heat_residual", ("nCells",), "K m"),
    ))


_MPAS_TRACER_ADVECTION = ("upwind", "tvd", "superbee")


def _mpas_tracer_advection(cfg: "DINOConfig") -> str:
    """Validate the configured tracer advection for the MPAS DINO path.

    MPASOceanModel only implements upwind / tvd / superbee; the FCT
    family (ppm_fct, fct2 — e.g. from the latlon-oriented ``r1_exact``
    preset) would be rejected deep inside model construction.  Raise
    here with actionable guidance instead (dispatch discipline).
    """
    if cfg.tracer_advection not in _MPAS_TRACER_ADVECTION:
        raise ValueError(
            f"DINOConfig.tracer_advection={cfg.tracer_advection!r} is not "
            f"available on the MPAS DINO path (supported: "
            f"{_MPAS_TRACER_ADVECTION}). The r1_exact preset is lat-lon "
            "only — override tracer_advection (e.g. "
            "dino_r1_exact_config(tracer_advection='tvd')) to run its "
            "other levers on MPAS."
        )
    return cfg.tracer_advection


def dino_mpas_model_config(
    mesh,
    cfg: DINOConfig | None = None,
    physics: bool = True,
):
    """Build (MPASOceanConfig, OceanPhysicsConfig) for DINO.

    Translates DINOConfig fields to the MPAS model + physics configs
    needed by ``MPASOceanModel``.

    Parameters
    ----------
    mesh : VoronoiMesh
        Used to derive a representative cell-resolution scalar for
        lateral mixing coefficients (``A_h ≈ 0.5·U_M·sqrt(<area>)``).
        For a quasi-uniform regional mesh this is the right magnitude;
        the per-cell variant matters more, but is unimplemented here
        and not pursued (Decisions Log 2026-05-14): a uniform-mesh
        approximation is within ~10% of the proper per-cell scaling.
    cfg : DINOConfig, optional
    physics : bool
        If True, include KPP + GM/Redi + enhanced-diffusion convection
        + Jerlov SW. If False, return ``physics=None`` (dycore only —
        for rest-state smoke tests).

    Returns
    -------
    model_config : MPASOceanConfig
    physics_config : OceanPhysicsConfig or None
    """
    from legoesm.ocean.mpas_config import MPASOceanConfig

    if cfg is None:
        cfg = DINOConfig()
    _mpas_tracer_advection(cfg)   # fail fast BEFORE any mesh access
    if cfg.vertical_coordinate != "zstar":
        raise ValueError(
            f"DINOConfig.vertical_coordinate={cfg.vertical_coordinate!r} "
            "is not available on the MPAS DINO path (MPAS keeps its own "
            "column handling). The r1_exact preset is lat-lon only — "
            "override vertical_coordinate='zstar' to run on MPAS.")
    if cfg.lateral_tracer_mixing != "geopotential":
        raise ValueError(
            f"DINOConfig.lateral_tracer_mixing="
            f"{cfg.lateral_tracer_mixing!r} is not available on the MPAS "
            "DINO path (the Redi-only iso-neutral recipe is wired for the "
            "lat-lon C-grid). Override lateral_tracer_mixing="
            "'geopotential' to run on MPAS.")
    if (cfg.barotropic_time_filter != "cosine" or cfg.barotropic_auto_cmax > 0
            or cfg.barotropic_face_depth != "min_rule"
            or cfg.barotropic_seed_face_depth != "min_rule"):
        raise ValueError(
            "DINOConfig.barotropic_time_filter="
            f"{cfg.barotropic_time_filter!r} / barotropic_auto_cmax="
            f"{cfg.barotropic_auto_cmax!r} / barotropic_face_depth="
            f"{cfg.barotropic_face_depth!r} / barotropic_seed_face_depth="
            f"{cfg.barotropic_seed_face_depth!r}: the MPAS DINO builder does "
            "not thread these (it would silently run different barotropic "
            "numerics — codex r9 P2). The centred split-explicit recipe is "
            "lat-lon only; override barotropic_time_filter='cosine' and "
            "barotropic_auto_cmax=0.0 to run on MPAS.")

    # Representative cell size from mean cell area (m).
    cell_dx_m = float(jnp.sqrt(jnp.mean(mesh.areaCell)))
    A_h = 0.5 * cfg.U_M * cell_dx_m
    K_h = 0.5 * cfg.U_T * cell_dx_m

    # MOM6 quadratic-with-floor drag: r = C_d * u_bg.
    bottom_drag_r = cfg.C_d_bottom * cfg.bottom_drag_bg_velocity

    model_config = MPASOceanConfig(
        rho_0=cfg.rho_0,
        A_h=A_h,
        # Equatorial-waveguide stabilizer (f→0): boosts A_h near the equator
        # with the same tight Gaussian the lat-lon A_h_eq_boost uses. Without
        # it the forced equatorial jet runs away on the implicit-CN MPAS path
        # — see the mpas_equatorial_visc_boost note in DINOConfig.
        equatorial_visc_boost=cfg.mpas_equatorial_visc_boost,
        K_h=K_h,
        A_v=cfg.A_v_bg_effective,   # TKE: 4× floor at the SW-corner stabilizer
        K_v=cfg.K_v_bg,
        bottom_drag_r=bottom_drag_r,
        bottom_drag_bg_velocity=cfg.bottom_drag_bg_velocity,
        bottom_drag_bbl_thickness=cfg.bottom_drag_bbl_thickness,
        bottom_drag_scheme=cfg.bottom_drag_scheme,
        bottom_drag_cd0=cfg.C_d_bottom,
        n_barotropic_substeps=cfg.n_barotropic_substeps,
        barotropic_solver=cfg.barotropic_solver,
        tracer_advection=_mpas_tracer_advection(cfg),
        implicit_vertical_mixing=True,
        eos=cfg.eos,                   # "wright" (default) | "nemo_seos" (paper)
    )

    if not physics:
        return model_config, None

    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.convection.config import (
        EnhancedDiffusionConfig, OceanConvectionConfig,
    )
    from legoesm.ocean.physics.lateral_mixing.config import (
        BiharmonicConfig, GMRediConfig, HarmonicConfig, LateralMixingConfig,
        VisbeckConfig,
    )
    from legoesm.ocean.physics.shortwave_penetration import (
        ShortwavePenetrationConfig,
    )
    from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
    from legoesm.ocean.physics.bottom_drag.config import BottomDragConfig

    if cfg.use_gm_redi and cfg.gm_kappa_scheme != "visbeck":
        raise ValueError(
            f"DINOConfig.gm_kappa_scheme={cfg.gm_kappa_scheme!r} is not "
            "supported on the MPAS grid (Treguier adaptive kappa is lat-lon "
            "C-grid only); use gm_kappa_scheme='visbeck' or --grid latlon.")
    if cfg.convection_evd_n2_time_level != "solver_state":
        raise ValueError(
            "DINOConfig.convection_evd_n2_time_level="
            f"{cfg.convection_evd_n2_time_level!r} is lat-lon C-grid only: "
            "the MPAS vmix bridge does not thread the Nnn/Nbb tracers and the "
            "Nnn eta that NEMO's zdfevd trigger arms need, so honouring it "
            "here would silently run the solver-state trigger; use --grid "
            "latlon or convection_evd_n2_time_level='solver_state'.")
    physics_config = OceanPhysicsConfig(
        vertical_mixing=_dino_vertical_mixing_config(cfg),
        lateral_mixing=LateralMixingConfig(
            scheme="gm_redi" if cfg.use_gm_redi else "none",
            # DECISION 75 (operator note BL addendum): stated, not
            # defaulted.  Both values are the ones main resolves to today and
            # both are inert on this card; a card's resolved configuration
            # must not depend on a library default.
            harmonic=HarmonicConfig(enforce_cfl=False),
            biharmonic=BiharmonicConfig(enforce_cfl=True),
            gm_redi=GMRediConfig(
                # Placeholders; ignored at runtime because Visbeck is enabled.
                # Anchored to visbeck_kappa_min so the static value is non-
                # degenerate if the Visbeck path is ever mis-wired.
                kappa_GM=cfg.visbeck_kappa_min,
                kappa_Redi=cfg.visbeck_kappa_min,
                S_max=cfg.redi_S_max,
                slope_scheme=cfg.gm_redi_slope_scheme,
                visbeck=VisbeckConfig(
                    enabled=True,
                    alpha=cfg.visbeck_alpha,
                    kappa_min=cfg.visbeck_kappa_min,
                    kappa_max=cfg.visbeck_kappa_max,
                ),
            ),
        ),
        convection=OceanConvectionConfig(
            scheme="enhanced_diffusion",
            enhanced_diffusion=EnhancedDiffusionConfig(
                K_conv=cfg.K_conv,
                # Same NEMO zdfevd hard-switch fidelity as the lat-lon path.
                smooth_transition=cfg.convection_smooth_transition,
                n2_mode=cfg.convection_n2_mode,
                n2_threshold=cfg.convection_n2_threshold,
                two_level_trigger=cfg.convection_two_level_trigger,
                # STATED, not inherited: the MPAS path applies convection as
                # an added tendency, so NEMO's zdfevd REPLACEMENT cannot be
                # expressed on it at all (mpas_physics raises on it).  This
                # mesh card runs legoESM's additive composition and says so,
                # rather than copying a lat-lon statement it cannot execute.
                evd_composition="additive",
            ),
        ),
        shortwave_penetration=ShortwavePenetrationConfig(
            water_type=cfg.jerlov_water_type,
        ),
        surface_forcing=SurfaceForcingConfig(scheme="none"),
        bottom_drag=BottomDragConfig(scheme="none"),  # using model-level drag
    )
    # Wire the physics INTO the model config (MPASOceanConfig.physics) — the
    # MPAS model gates KPP/GM-Redi/convection on ``config.physics is not None``
    # (ocean_model_mpas.py). The lat-lon path does this via
    # LatLonCGridOceanConfig.from_flat(physics=...); without it here the run_dino
    # caller (``model_cfg, _ = dino_mpas_model_config(...)``) drops the returned
    # physics_config and the MPAS ocean runs DYCORE-ONLY (no boundary-layer
    # mixing, no eddy parameterization, no convection).
    model_config = model_config._replace(physics=physics_config)
    return model_config, physics_config


# ---------------------------------------------------------------------
# Experiment-registry interface (expected by AVAILABLE_EXPERIMENTS in
# legoesm.ocean.experiments.__init__). Thin grid-type dispatchers that
# call the lat-lon and MPAS builders defined above.
# ---------------------------------------------------------------------

def create_initial_conditions(grid_type: str, grid, z_coord,
                               config: DINOConfig | None = None):
    """Build the DINO initial state for ``grid_type ∈ {"latlon","mpas"}``."""
    if config is None:
        config = DINOConfig()
    if grid_type == "latlon":
        return dino_lat_lon_state(grid, z_coord, config)
    if grid_type == "mpas":
        return dino_mpas_state(grid, z_coord, config)
    raise ValueError(f"Unknown grid_type: {grid_type!r}; "
                     f"DINO supports 'latlon' (Mercator) and 'mpas' "
                     f"(regional Voronoi).")


def create_forcings(grid_type: str, grid, z_coord,
                    config: DINOConfig | None = None):
    """Return (model_config, physics_config, surface_forcing_arrays).

    ``surface_forcing_arrays`` is a precomputed dict (wind τ, T*, S*,
    Q_sr); apply per timestep via
    ``apply_dino_{lat_lon,mpas}_surface_forcing``.
    """
    if config is None:
        config = DINOConfig()
    if grid_type == "latlon":
        model_cfg, phys_cfg = dino_lat_lon_model_config(grid, config, physics=True)
        forcing = dino_lat_lon_surface_forcing_arrays(grid, config)
    elif grid_type == "mpas":
        model_cfg, phys_cfg = dino_mpas_model_config(grid, config, physics=True)
        forcing = dino_mpas_surface_forcing_arrays(grid, config)
    else:
        raise ValueError(f"Unknown grid_type: {grid_type!r}")
    return {"model_config": model_cfg,
            "physics_config": phys_cfg,
            "surface_forcing": forcing}


def validate_results(final_state, diagnostics: dict | None = None,
                     config: DINOConfig | None = None) -> tuple[bool, str]:
    """Basic shake-down validation: no NaN, T/S in physical range,
    velocities not absurd. Multi-decade-spinup checks (ACC transport,
    MOC topology, σ_2 stratification) are out of scope for the local
    1-year cap and live in the long-run analysis pipeline."""
    if config is None:
        config = DINOConfig()
    notes = []
    for fld in ("u", "T", "S", "eta"):
        data = getattr(final_state, fld).data
        import jax.numpy as jnp
        if not bool(jnp.all(jnp.isfinite(data))):
            return False, f"NaN/Inf in final {fld}"
    import numpy as np
    mask = np.asarray(final_state.land_mask.data) > 0.5
    T = np.asarray(final_state.T.data)
    S = np.asarray(final_state.S.data)
    if mask.any():
        T_oc = T[mask, :] if T.ndim == 3 else T[mask]
        S_oc = S[mask, :] if S.ndim == 3 else S[mask]
        if not (-3.0 < T_oc.min() and T_oc.max() < 32.0):
            return False, f"T out of range [{T_oc.min():.2f},{T_oc.max():.2f}]"
        if not (30.0 < S_oc.min() and S_oc.max() < 40.0):
            return False, f"S out of range [{S_oc.min():.2f},{S_oc.max():.2f}]"
    u_max = float(np.max(np.abs(final_state.u.data)))
    eta_max = float(np.max(np.abs(final_state.eta.data)))
    if u_max > 5.0:
        return False, f"|u| max = {u_max:.2f} m/s — instability"
    if eta_max > 5.0:
        return False, f"|η| max = {eta_max:.2f} m — barotropic blowup"
    notes.append(f"|u|max={u_max:.3f}, |η|max={eta_max:.3f}")
    return True, ", ".join(notes)


EXPERIMENT_CONFIG = {
    "name": "dino",
    "description": (
        "DINO (Diabatic Neverworld Ocean) — Kamm et al. 2025 GMD. "
        "Pole-to-pole sector basin with a re-entrant channel; tests "
        "diabatic processes (convection, deep water formation, MOC) "
        "in an idealized configuration."
    ),
    "scientific_purpose": (
        "Replicate the DINO 1° R1 reference experiment for testing "
        "and training subgrid eddy parameterizations. Provides ACC, "
        "MOC, MHT, and σ_2 stratification benchmarks."
    ),
    "reference": "Kamm, D., Deshayes, J., & Madec, G. (2025). DINO. GMD 18, 8091-8107.",
    "config_class": DINOConfig,
    "create_initial_conditions": create_initial_conditions,
    "create_forcings": create_forcings,
    "validate": validate_results,
    "default_duration": 30.0,   # days (1-month shake-down)
    "quick_duration": 1.0,      # days (smoke test)
    "grid_support": {
        "cubed_sphere": False,  # not implemented; basin-channel topology incompatible
        "latlon": True,         # Mercator, n_lon=50 = 1° R1
        "mpas": True,           # regional Voronoi, 97 km
        "spectral": False,
    },
}


# ---------------------------------------------------------------------
# Production-time surface forcing applicators (Phase 4)
#
# Applied as explicit external tendencies after each model.step(), NOT
# through legoESM's `OceanSurfaceForcing` / surface_forcing physics path
# (the general API uses timescales not heat-flux coefficients, and
# doesn't subtract Q_sr per paper eq 8). See Decisions Log 2026-05-14.
# ---------------------------------------------------------------------

#: How far ``degrees(grid.lat)`` may sit from NEMO's own ladder and still be
#: NEMO's DINO frame -- see :func:`_nemo_dino_source_lat_deg`.
_NEMO_DINO_FRAME_TOL_DEG = 1e-3

#: How far a run's reference cell thicknesses may sit from NEMO's ``e3t_1d``
#: and still be NEMO's DINO ladder.  Sized like the latitude bound: the fp32
#: policy moves this ladder by ~2e-4 m on its thickest (475 m) cell, while a
#: genuinely different ladder differs by metres.
_NEMO_DINO_LADDER_TOL_M = 1e-2


def _nemo_dino_source_lat_deg(grid):
    """NEMO's own degree-valued ``gphit`` for ``grid``, or ``None``.

    ``nemo_literal`` forcing has to be evaluated at the latitudes NEMO's
    ``usr_def_hgr`` STORED (usrdef_hgr.F90:95-107), not at a
    radians->degrees round-trip of them and not at a hand-rebuilt ladder.
    UNTIL 2026-09-10 this rebuilt the ladder here, deriving its Mercator
    spacing as ``(lon_east - lon_west) / n_lon`` -- 51/52 = 0.98077 deg on
    the true frame, against NEMO's ``rn_e1_deg = 1.0`` -- so the latitudes
    were up to 0.737 deg wrong.  On the standalone card that is 8.8e-3 N/m2
    of stress, 4% of the 0.1999 N/m2 peak; on the BRIDGED probes, whose
    lon_east/lon_west differ, the worst measured case is 3.63e-2 N/m2 --
    18% of peak, and 4.71e-2 on the TKE stress modulus.  There is now no
    second ladder: the values come from
    :func:`~legoesm.ocean.fidelity.nemo_dino_mesh.nemo_dino_hgr`, the SAME
    transcription :func:`nemo_faithful_dino_domain` builds the grid from.

    Returns ``None`` when ``grid`` is not NEMO's DINO frame, in which case
    the caller evaluates at the grid's OWN cell latitudes -- the only
    latitudes such a grid has.  A grid that HAS NEMO's shape but not NEMO's
    latitudes raises: guessing which mesh it is would be the silent
    substitution this helper exists to prevent.

    THE IDENTIFICATION BOUND IS NOT A TOLERANCE ON THE ANSWER -- the returned
    ladder is always the exact transcription.  It is sized to separate two
    measured populations and nothing else: ``degrees(grid.lat)`` sits 1.4e-14
    deg from the ladder under the fp64 policy and 7.1e-6 deg under the
    DEFAULT fp32 policy (the geometry is stored at the live policy), while
    the wrong-spacing ladder this replaced was 0.737 deg away.  1e-3 deg is
    140x above the fp32 case and 700x below the wrong-mesh case.  A tighter
    bound was tried and is a TRAP: at 1e-9 an fp32 run silently took the
    fallback, so the standalone card's stress depended on the global
    precision policy.
    """
    import jax

    from legoesm.ocean.fidelity.nemo_dino_mesh import (
        nemo_dino_domain_size, nemo_dino_hgr)

    n_lon, n_lat, _jpk = nemo_dino_domain_size()
    if (int(grid.n_lat), int(grid.n_lon)) != (n_lat, n_lon):
        return None
    # LONGITUDES TOO.  A grid shifted by 180 deg has the same shape and the
    # same latitudes and is emphatically not this basin.
    lam_t = nemo_dino_hgr()["lam_t"]
    if not np.allclose(np.asarray(jnp.degrees(grid.lon), dtype=np.float64),
                       lam_t, rtol=0.0, atol=_NEMO_DINO_FRAME_TOL_DEG):
        return None
    if isinstance(grid.lat, jax.core.Tracer):
        raise ValueError(
            "dino_lat_lon_surface_forcing_arrays / "
            "dino_lat_lon_initial_state_arrays are SETUP-time builders and "
            "read the grid's latitudes as concrete values; they cannot run "
            "with a traced geometry. Build the forcing and the initial state "
            "outside jit/vmap and pass the arrays in.")
    phi_t = nemo_dino_hgr()["phi_t"]                     # (n_lat,) degrees
    gap = float(np.max(np.abs(
        np.asarray(jnp.degrees(grid.lat), dtype=np.float64) - phi_t)))
    if gap > _NEMO_DINO_FRAME_TOL_DEG:
        raise ValueError(
            f"grid is {n_lat}x{n_lon} -- NEMO's DINO frame -- but its "
            f"latitudes are {gap:.3e} deg from NEMO's own ladder, far beyond "
            f"the {_NEMO_DINO_FRAME_TOL_DEG:g} deg identification bound. "
            "Refusing to hand it NEMO's latitudes, and refusing to guess "
            "which mesh it is.")
    return phi_t


def dino_lat_lon_surface_forcing_arrays(
    grid, cfg: DINOConfig | None = None, *, wind_lat_deg=None,
):
    """Pre-compute lat-lon Mercator forcing fields that don't depend on state.

    Returns dict with:
      ``tau_u_face`` (n_lat, n_lon+1) — zonal wind stress at u-faces
      ``T_star_2d``  (n_lat, n_lon)   — annual-mean T restoring target
      ``S_star_2d``  (n_lat, n_lon)   — S restoring target with eq dip
      ``Q_sr_2d``    (n_lat, n_lon)   — annual-mean surface solar
    """
    if cfg is None:
        cfg = DINOConfig()

    lat_1d = jnp.degrees(grid.lat)               # (n_lat,)
    wind_lat_1d = lat_1d
    if cfg.dino_wind_profile_evaluation == "nemo_literal":
        sourced = wind_lat_deg is None
        if sourced:
            wind_lat_deg = _nemo_dino_source_lat_deg(grid)
        if wind_lat_deg is not None:
            wind_lat_1d = jnp.asarray(wind_lat_deg, dtype=jnp.float64)
            if wind_lat_1d.shape != lat_1d.shape:
                raise ValueError(
                    f"wind_lat_deg shape {wind_lat_1d.shape} != grid latitude "
                    f"shape {lat_1d.shape}")
            if sourced:
                # usrdef_sbc.F90:221 evaluates the wind at ``gphiu``, and
                # :174-181 / :233-238 / :268 evaluate S*, T* and the solar
                # flux at ``gphit``.  On DINO's Mercator mesh those are the
                # SAME array -- ``zuj`` and ``ztj`` are the same operand and
                # go through the same expression (usrdef_hgr.F90:96-97,
                # :106-107), verified bit-for-bit against mesh_mask -- so the
                # one ladder serves all four, and taking it from the source
                # degrees removes the radians round-trip (which moves 8 of the
                # 199 rows by 1.4e-14 deg under fp64, and 198 of them by
                # 7.1e-6 deg under the fp32 policy).
                #
                # ONLY when we sourced the ladder ourselves.  An EXPLICIT
                # ``wind_lat_deg`` names the WIND and moves the wind alone: a
                # caller that deliberately passes a different stagger (gphiv
                # would move T* by 0.186 K) must not silently redefine the
                # restoring targets as well.
                lat_1d = wind_lat_1d
    T_star_1d = dino_T_star_annual_mean(lat_1d, cfg)
    S_star_1d = dino_S_star(lat_1d, cfg)
    Q_sr_1d = dino_Q_sr_annual_mean(lat_1d, cfg)
    tau_u_1d = dino_wind_stress(wind_lat_1d, cfg)     # (n_lat,)

    shape_2d = (grid.n_lat, grid.n_lon)
    tau_u_cell_1d = dino_wind_stress(wind_lat_1d, cfg)  # τ at CELL lats
    # NEMO taum (usrdef_sbc:222-223): |τ|, boosted x1.3 in the westerlies
    # (utau > 0) — the TKE surface input only, never the momentum stress.
    taum_1d = jnp.abs(tau_u_cell_1d) * jnp.where(
        tau_u_cell_1d > 0.0, cfg.taum_westerly_boost, 1.0)
    return {
        "lat_deg_1d": lat_1d,   # for the seasonal (annual-cycle) recompute
        "tau_u_cell_2d": jnp.broadcast_to(tau_u_cell_1d[:, None], shape_2d),
        "taum_2d": jnp.broadcast_to(taum_1d[:, None], shape_2d),
        "T_star_2d": jnp.broadcast_to(T_star_1d[:, None], shape_2d),
        "S_star_2d": jnp.broadcast_to(S_star_1d[:, None], shape_2d),
        "Q_sr_2d":   jnp.broadcast_to(Q_sr_1d[:, None], shape_2d),
        "tau_u_face": jnp.broadcast_to(
            tau_u_1d[:, None], (grid.n_lat, grid.n_lon + 1)
        ),
    }


def dino_step_surface_forcing(forcing):
    """OceanSurfaceForcing for model.step() when ``wind_through_step``.

    Carries ONLY the wind: ``tau_x`` (cell-centred zonal stress; the PE
    external-tau block applies the ocean reaction and the top-layer
    deposit) and ``taum`` (the NEMO stress-modulus channel with the
    usrdef x1.3 westerly boost, consumed by the TKE surface input).
    Heat/salt/SW stay on the analytic post-step applicator.
    """
    from legoesm.ocean.state import OceanSurfaceForcing

    # SIGN CONVENTION: the PE external-tau block treats (tau_x, tau_y) in
    # the ATMOSPHERIC convention and applies the OCEAN REACTION -tau (see
    # compute_omip2_surface_forcing).  DINO's analytic tau is the stress ON
    # the ocean (+0.2 Pa accelerates the ocean eastward), so negate here;
    # taum is a modulus (sign-free).
    return OceanSurfaceForcing(
        tau_x=-forcing["tau_u_cell_2d"],
        tau_y=jnp.zeros_like(forcing["tau_u_cell_2d"]),
        taum=forcing["taum_2d"],
    )


def _check_surface_tendency_placement(cfg, return_rate: bool) -> None:
    """Couple ``cfg.surface_tendency_placement`` to the ``return_rate`` route.

    #1492 review C2: the config field was DECORATIVE -- three call sites each
    derived their own ``return_rate`` boolean and separately stamped the field
    onto ``cfg``, so a caller that set ``surface_tendency_placement=
    "leapfrog_rhs"`` but forgot ``return_rate=True`` silently got the LEGACY
    placement, which discards ~56% of every applied surface flux (retention
    (1-2*gamma)/(2*(1-gamma)) = 4/9 at gamma=0.1).  A config field that lies
    about what will happen is exactly the silent-dispatch class the repo's
    hardening doctrine exists to close, so make it load-bearing: any
    disagreement between the declared placement and the actual route raises.
    """
    placement = getattr(cfg, "surface_tendency_placement", "applied_now")
    if placement not in ("applied_now", "leapfrog_rhs"):
        raise ValueError(
            f"Unknown DINOConfig.surface_tendency_placement {placement!r}: "
            "expected 'applied_now' or 'leapfrog_rhs'.")
    if (placement == "leapfrog_rhs") != bool(return_rate):
        raise ValueError(
            f"surface_tendency_placement={placement!r} disagrees with "
            f"return_rate={return_rate!r}: 'leapfrog_rhs' REQUIRES "
            "return_rate=True (the rate is threaded into the Nnn leapfrog "
            "RHS via model.step(external_tracer_rate=...)), and "
            "'applied_now' REQUIRES return_rate=False (post-step state "
            "mutation). Mixing them silently reverts to legacy placement "
            "(#1492).")


def apply_dino_lat_lon_surface_forcing(state, forcing, z_coord, cfg, dt,
                                        t_seconds=None, return_rate=False):
    """Apply DINO surface forcing on the lat-lon Mercator grid.

    Components (paper eqs 7-10):
      eq 7  — wind τ_u → top-layer u tendency
      eq 8  — non-solar T restoring (A_θ(T*-T) − Q_sr) at top layer,
               via legoesm.ocean.physics.surface_forcing.restoring with
               implicit=True (analytical implicit-Euler — stable for
               any dt; required for DINO at paper-spec K_conv=100,
               τ_T=11.85 days; see issue #266 / PR #267)
      eq 9  — A_S(S*-S) salinity restoring at top layer (also implicit)
      eq 10 — Jerlov type I column-distributed Q_sr through all levels

    ``return_rate`` (#1492, ``DINOConfig.surface_tendency_placement=
    "leapfrog_rhs"``): when True, T/S are NOT mutated here — instead this
    returns ``(state, (dT_dt, dS_dt))`` where ``state`` is UNCHANGED (u still
    gets its wind kick, unless ``wind_through_step``) and ``(dT_dt, dS_dt)``
    is the SAME full-column tendency the default path would have applied
    (``dT_dt_restoring``/``dS_dt_col`` below), for the caller to thread into
    ``model.step(..., external_tracer_rate=(dT_dt, dS_dt))`` so it is summed
    into the EXPLICIT tendency on the Nnn pass — matching NEMO's
    ``tra_sbc(Nnn, ts, Nrhs)`` placement (see DINOConfig.
    surface_tendency_placement docstring). Default False = legacy state-
    mutation path, bit-identical.

    Returns a new state (immutable update of T, S, u) when
    ``return_rate=False``; ``(state, (dT_dt, dS_dt))`` otherwise.
    """
    # #1492 C2: make cfg.surface_tendency_placement load-bearing (was
    # decorative -- a caller could declare "leapfrog_rhs" and silently get
    # the legacy 4/9-retention placement).
    _check_surface_tendency_placement(cfg, return_rate)

    from legoesm.ocean.physics.surface_forcing.config import (
        RestoringConfig, tau_from_flux_coefficient,
    )
    from legoesm.ocean.physics.surface_forcing.restoring import (
        restoring_surface_forcing,
    )

    dz_0 = float(z_coord.dz_ref[0])
    cell_mask = state.land_mask.data

    # Oracle annual cycle (ln_ann_cyc): T* and Q_sr are TIME-DEPENDENT —
    # recompute from the 360-day-year phases at this step's model time.
    # Fail loud if the caller did not thread t_seconds (a silent fallback
    # to the annual-mean arrays would fake the seasonal run).
    T_star_2d = forcing["T_star_2d"]
    Q_sr_2d = forcing["Q_sr_2d"]
    if getattr(cfg, "forcing_annual_cycle", False):
        if t_seconds is None:
            raise ValueError(
                "DINOConfig.forcing_annual_cycle=True requires t_seconds "
                "to be passed to apply_dino_lat_lon_surface_forcing")
        _lat1 = forcing["lat_deg_1d"]
        _shape = T_star_2d.shape
        T_star_2d = jnp.broadcast_to(
            dino_T_star_seasonal(_lat1, t_seconds, cfg)[:, None], _shape)
        Q_sr_2d = jnp.broadcast_to(
            dino_Q_sr_seasonal(_lat1, t_seconds, cfg)[:, None], _shape)

    # trasbc.F90:152-153 divisor (#1226): NEMO's combined non-solar flux
    # qns = A_theta*(T*-T) - Q_sr (usrdef_sbc.F90:279, a pure W/m^2 flux --
    # dz_0-INDEPENDENT) is divided ONCE by the LIVE top-cell thickness
    # e3t(:,:,1,Kmm) = e3t_0*(1+r3t) (domzgr_substitute.h90:139,
    # r3t=ssh/ht_0 domqco.F90:160). legoESM expresses the SAME physical
    # rate via a restoring TIMESCALE tau_T = rho_0*c_p*dz_0/A_theta (this
    # is the K/s -> flux-content conversion, algebraically identical to
    # dividing qns's flux-content form by dz_0) -- so the live divisor
    # must feed dz_0 itself, BEFORE tau_T/tau_S and the Q_sr-subtraction
    # term are built, not rescale the OUTPUT tendency after the fact: with
    # RestoringConfig.implicit=True the denominator is (tau_T + dt), which
    # is NOT proportional to 1/dz_0 in general (only the tau_T->dz_0 map
    # itself is), so an after-the-fact dz_0/dz_0_live rescale of the
    # implicit-Euler output is WRONG whenever dt is not negligible next to
    # tau_T (this WAS tried and measured ~1.2% off against the independent
    # transcription below -- retracted, see test file).
    # "static" (DEFAULT, bit-identical legacy) keeps dz_0 a per-run SCALAR
    # (z_coord.dz_ref[0]) exactly as before. "nemo_live" replaces it with
    # the 2D live array dz_0*(1+r3t) -- tau_T/tau_S/the Q_sr subtraction
    # all become per-column, matching NEMO's single live e3t division.
    divisor = getattr(cfg, "surface_flux_divisor", "static")
    if divisor == "static":
        dz_0_live = dz_0
    elif divisor == "nemo_live":
        from legoesm.ocean.eos import nemo_r3t_stretch
        stretch = nemo_r3t_stretch(z_coord, state.eta.data, state.H_bathy.data)
        dz_0_live = dz_0 * stretch
    else:
        raise ValueError(
            f"Unknown DINOConfig.surface_flux_divisor {divisor!r}: expected "
            "'static' or 'nemo_live'.")

    # T/S restoring via the legoESM module with implicit=True. Paper
    # eq 8 split = subtract_qsr=True (Q_sr provided as sw_down).
    tau_T = tau_from_flux_coefficient(cfg.A_theta, cfg.rho_0, cfg.c_p, dz_0_live)
    tau_S = tau_from_flux_coefficient(cfg.A_S, cfg.rho_0, 1.0, dz_0_live)
    restoring_cfg = RestoringConfig(
        tau_T=tau_T, tau_S=tau_S,
        T_star_array=T_star_2d,
        S_star_array=forcing["S_star_2d"],
        subtract_qsr=True,
        implicit=True,
    )
    rest_out = restoring_surface_forcing(
        state.T.data, state.S.data, _LatLonGridShim(state, cell_mask),
        restoring_cfg,
        sw_down=Q_sr_2d, dt=dt,
        rho_0=cfg.rho_0, c_p=cfg.c_p, dz_0=dz_0_live,
    )
    dT_dt_top = rest_out.dT_dt[..., 0]
    dS_dt_top = rest_out.dS_dt[..., 0]

    # Jerlov SW penetration through the column (eq 10): 3D tendency.
    # Q_sr is added to the column distribution AND subtracted from the
    # surface non-solar flux (handled by restoring.subtract_qsr above)
    # so total heat is conserved (eq 8 + eq 10 = A_θ(T*-T)).
    jacobian = jnp.ones_like(state.eta.data)
    sw_cfg = ShortwavePenetrationConfig(water_type=cfg.jerlov_water_type)
    # traqsr.F90:665-712 qsr_2BD LIVE gdepw ladder (#1226, DINOConfig.
    # shortwave_penetration_ladder docstring above): "static" (default)
    # passes z_half_stretch=None, bit-identical to before this fix.
    # "nemo_live" feeds the SAME eos.nemo_r3t_stretch factor
    # surface_flux_divisor="nemo_live" uses above -- an INDEPENDENT gate
    # (traqsr.F90 is a separate NEMO routine from trasbc.F90), so its own
    # stretch is computed here rather than reusing the "stretch" local from
    # the surface_flux_divisor branch (which is only bound when THAT field
    # is also "nemo_live").
    ladder = getattr(cfg, "shortwave_penetration_ladder", "static")
    if ladder == "static":
        z_half_stretch = None
    elif ladder == "nemo_live":
        from legoesm.ocean.eos import nemo_r3t_stretch
        z_half_stretch = nemo_r3t_stretch(z_coord, state.eta.data, state.H_bathy.data)
    else:
        raise ValueError(
            f"Unknown DINOConfig.shortwave_penetration_ladder {ladder!r}: "
            "expected 'static' or 'nemo_live'.")
    dT_dt_sw = shortwave_penetration_tendency(
        sw_down=Q_sr_2d,
        z_coord_dz_ref=z_coord.dz_ref,
        z_coord_z_half_ref=z_coord.z_half_ref,
        jacobian=jacobian, config=sw_cfg,
        rho_0=cfg.rho_0, c_sw=cfg.c_p,
        z_half_stretch=z_half_stretch,
    )

    # Combine: forward-Euler tracer update with all tendencies summed.
    # Restoring tendency is "effective" (already accounts for implicit
    # Euler at given dt — stable for any dt). Mask land everywhere.
    # dT_dt_top/dS_dt_top carry the (possibly live-rescaled) restoring +
    # Q_sr-subtraction tendency at level 0 only; dT_dt_sw is the full-column
    # Jerlov penetration, independently gated by shortwave_penetration_ladder
    # (traqsr.F90 is a separate NEMO routine from trasbc.F90/surface_flux_divisor).
    mask3 = cell_mask[..., None]
    dT_dt_restoring = dT_dt_sw.at[..., 0].add(dT_dt_top) * mask3
    dS_dt_col = rest_out.dS_dt.at[..., 0].set(dS_dt_top) * mask3

    # u tendency at u-faces (eq 7) — SKIPPED when the wind goes through
    # model.step(surface_forcing=...) (wind_through_step: the dynamics-core
    # external-tau block owns it; applying here too would double the wind).
    if getattr(cfg, "wind_through_step", False):
        new_u = state.u.data
    else:
        u_top = state.u.data[..., 0]
        du_dt_top = dino_top_layer_u_tendency(forcing["tau_u_face"], dz_0, cfg)
        u_face_mask = state.u_mask.data
        new_u_top = u_top + dt * du_dt_top * u_face_mask
        new_u = state.u.data.at[..., 0].set(new_u_top)

    state_u = state._replace(
        u=Field(data=new_u, name=state.u.name, dims=state.u.dims, units=state.u.units),
    )
    if return_rate:
        return state_u, (dT_dt_restoring, dS_dt_col)

    new_T = state.T.data + dt * dT_dt_restoring
    new_S = state.S.data + dt * dS_dt_col
    return state_u._replace(
        T=Field(data=new_T, name=state.T.name, dims=state.T.dims, units=state.T.units),
        S=Field(data=new_S, name=state.S.name, dims=state.S.dims, units=state.S.units),
    )


class _LatLonGridShim:
    """Tiny adapter so restoring_surface_forcing can pull a (n_lat, n_lon)
    grid_lat from the state's land_mask shape — avoids passing the full
    grid object through the applicator signature."""
    def __init__(self, state, cell_mask):
        # The arrays we feed already have shape (n_lat, n_lon, nlev) for T/S
        # and (n_lat, n_lon) for sw_down/T_star_array, so grid_lat just
        # needs to broadcast to (n_lat, n_lon).
        self.grid_lat = jnp.zeros_like(cell_mask)  # values irrelevant
                                                    # (T*/S* are user-arrays)


def dino_mpas_surface_forcing_arrays(mesh, cfg: DINOConfig | None = None):
    """Pre-compute MPAS regional forcing fields.

    Returns dict with:
      ``T_star_1d`` (nCells,) — annual-mean T restoring target
      ``S_star_1d`` (nCells,) — S restoring target with eq dip
      ``Q_sr_1d``   (nCells,) — annual-mean surface solar
      ``tau_normal`` (nEdges,) — wind stress projected onto edge normal
        (τ_v = 0 for DINO, so τ_n = τ_u · cos(angleEdge))
    """
    if cfg is None:
        cfg = DINOConfig()

    lat_c_deg = jnp.degrees(mesh.latCell)
    T_star_1d = dino_T_star_annual_mean(lat_c_deg, cfg)
    S_star_1d = dino_S_star(lat_c_deg, cfg)
    Q_sr_1d = dino_Q_sr_annual_mean(lat_c_deg, cfg)

    lat_e_deg = jnp.degrees(mesh.latEdge)
    tau_u_e = dino_wind_stress(lat_e_deg, cfg)         # (nEdges,)
    tau_normal = tau_u_e * jnp.cos(mesh.angleEdge)     # (nEdges,)

    return {
        "T_star_1d": T_star_1d,
        "S_star_1d": S_star_1d,
        "Q_sr_1d": Q_sr_1d,
        "tau_normal": tau_normal,
    }


def apply_dino_mpas_surface_forcing(state, forcing, z_coord, cfg, dt,
                                    t_seconds=None):
    """Apply DINO surface forcing on the MPAS regional mesh.

    Same physics as lat-lon (paper eqs 7-10) with edge-projected wind
    and 1D cell-indexed T*, S*, Q_sr.
    """
    if getattr(cfg, "forcing_annual_cycle", False):
        raise NotImplementedError(
            "DINOConfig.forcing_annual_cycle=True is wired on the lat-lon "
            "DINO path only (seasonal T*/Q_sr recompute); the MPAS apply "
            "still uses the annual-mean arrays — reject rather than "
            "silently run the wrong forcing.")
    dz_0 = float(z_coord.dz_ref[0])
    cell_mask = state.land_mask.data                  # (nCells,)

    # T tendency at top layer (eq 8)
    T_top = state.T.data[:, 0]                         # (nCells,)
    dT_dt_top = dino_top_layer_T_tendency(
        T_top, forcing["T_star_1d"], forcing["Q_sr_1d"], dz_0, cfg,
    )

    # Jerlov SW penetration through the column (eq 10)
    jacobian = jnp.ones_like(state.eta.data)           # (nCells,)
    sw_cfg = ShortwavePenetrationConfig(water_type=cfg.jerlov_water_type)
    dT_dt_sw = shortwave_penetration_tendency(
        sw_down=forcing["Q_sr_1d"],
        z_coord_dz_ref=z_coord.dz_ref,
        z_coord_z_half_ref=z_coord.z_half_ref,
        jacobian=jacobian,
        config=sw_cfg,
        rho_0=cfg.rho_0,
        c_sw=cfg.c_p,
    )  # (nCells, nlev)

    new_T = state.T.data + dt * dT_dt_sw * cell_mask[:, None]
    new_T_top = new_T[:, 0] + dt * dT_dt_top * cell_mask
    new_T = new_T.at[:, 0].set(new_T_top)

    # S tendency at top layer (eq 9)
    S_top = state.S.data[:, 0]
    dS_dt_top = dino_top_layer_S_tendency(
        S_top, forcing["S_star_1d"], dz_0, cfg,
    )
    new_S_top = S_top + dt * dS_dt_top * cell_mask
    new_S = state.S.data.at[:, 0].set(new_S_top)

    # u tendency at edges (eq 7). The MPAS dynamics gates fluxes to
    # land cells internally, so no explicit per-edge mask is needed.
    u_top = state.u.data[:, 0]
    du_dt_top = dino_top_layer_u_tendency(forcing["tau_normal"], dz_0, cfg)
    new_u_top = u_top + dt * du_dt_top
    new_u = state.u.data.at[:, 0].set(new_u_top)

    return state._replace(
        T=Field(data=new_T, name=state.T.name, dims=state.T.dims, units=state.T.units),
        S=Field(data=new_S, name=state.S.name, dims=state.S.dims, units=state.S.units),
        u=Field(data=new_u, name=state.u.name, dims=state.u.dims, units=state.u.units),
    )
