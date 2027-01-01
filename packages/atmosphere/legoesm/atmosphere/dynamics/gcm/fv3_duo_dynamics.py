"""FV3 six-face duo-cube dycore — ModelDriver wrapper over the certified lane.

Wires ``legoesm.core.fv3_dynamics`` (the JAX ``fv_dynamics`` twin,
module 6 of the duo port) into the model: DRY dynamics, fp64, DCMIP16
baroclinic wave IC.  The only physics is the certified Held-Suarez step,
applied by the driver lane (``_run_fv3_duo``) when
``held_suarez_forcing`` is set — this model class itself stays
dynamics-only.  Every restriction is the certified lane's own contract,
enforced loudly here and at the component factory rather than assumed:

* moist coupling is routed ONLY by ``FV3DuoConfig.moist`` (2026-09-24):
  it passes the oracle's ``zvir`` with tracer 0 as specific humidity and
  builds the moist IC; the default deck stays adiabatic (``zvir = 0``,
  ``dp1`` never formed).  ``consv_te`` is opt-in (moist and negative arms are refused);
* f64 is the DEFAULT and certified storage dtype (``storage_dtype``);
  the phase gates enforce dtype UNIFORMITY and ``step`` enforces the
  configured storage dtype at the boundary. fp32/mixed storage is
  accepted by the config but the RUNTIME is not yet wired (refused at
  construction);
* vertical coordinates are selected by ``eta``: analytic L5/L10,
  CAM6 L32, or source-default FV3 L40; unsupported table/km pairs raise;
* ``kord_tm`` must be NEGATIVE: a positive value selects a different
  remap operator (fv_mapz.F90:495-501) that is not ported.

State contract: ``step(state, dt)`` takes and returns ONE bundled pytree
``{"state", "press", "q", "omga", "nh"}`` — the exact dicts
``fv_dynamics_step`` threads (face-stacked prognostics; the pressure
bundle ``p_var`` builds; ``q`` a list of face-stacked passenger tracers;
``omga`` an output-only passenger whose values are meaningless on this
lane; ``nh`` the NH carry, ``None`` on the hydrostatic arm).  The caller
threads the WHOLE bundle into the next call (C4); the wrapper never
mutates an argument.

Constants: ``FV3_KAPPA`` / ``FV3_CP_AIR`` are the FMS **GFS** set the
pinned oracle binary links (asserted from the oracle run's own log by the
parity runner) — deliberately NOT ``legoesm.constants``; the two differ
at ~1e-4 relative and mixing them was the 2026-08-07 IC-parity confound.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.fv3_acoustic_3d import (
    D_CON_NH_CLOSURES, build_nh_carry, validate_d_con_limiter_width_frac)
from legoesm.core.fv3_cgrid_phase_3d import state_3d_to_jax
from legoesm.core.fv3_dynamics import (
    make_fv_dynamics_step_jit,
    p_var_hydrostatic,
    p_var_nonhydrostatic,
    cube_rotation,
)
from legoesm.core.fv3_native_dcmip16_ic import (
    dcmip16_bc_six_face_state,
    dcmip16_terminator_six_face,
    make_nh_delz,
)
from legoesm.core.fv3_native_eta import set_eta_analytic
from legoesm.core.fv3_native_state_3d import field_shape
from legoesm.core.fv3_tracer2d import check_nsplt_schedule
from legoesm.grids.fv3_native_gridstruct import (FV3_CP_AIR, FV3_KAPPA,
                                                 FV3_RDGAS, FV3_RVGAS)

#: The bundled-pytree keys ``step`` threads — the ``fv_dynamics_step``
#: return keys minus its non-array metadata.
FV3_DUO_STATE_KEYS = ("state", "press", "q", "omga", "nh")


#: The certified oracle deck's damping (DUO_TAIL_CFG: del-6, 0.12; no top
#: sponge).  Oracle-parity tooling and tests pin it: ``FV3DuoConfig(km=...,
#: **ORACLE_DAMPING)``.  The config DEFAULTS are the production values.
#: ``vtdm4`` is pinned explicitly: the oracle deck's own 0.12 (input.nml),
#: NOT the production FV3-rule value ``d4_bg / 3`` (see ``duo_sw_deck``).
#: ``beta`` is pinned to 0.0: the oracle decks set no ``beta`` (fv_arrays
#: default 0, one_grad_p), NOT the production 0.4 (``resolve_pgrad_beta``).
#: ``conserve_energy`` is a legoESM addition and ``conserve_momentum`` FV3's
#: ``consv_am``, off in every oracle deck.
ORACLE_DAMPING = {"nord": 2, "d4_bg": 0.12, "vtdm4": 0.12,
                  "sponge_del2_top_layers": 0, "beta": 0.0,
                  "conserve_energy": False, "conserve_momentum": False}


class FV3DuoConfig(NamedTuple):
    """Deck constants of the certified duo lane (all STATIC — baked into
    the compiled step; a new value is a new compile).

    Defaults are the pinned oracle deck's resolved namelist
    (``full_step_oracle_parity.py``: k_split=1, n_split=8,
    kord_mt=9, kord_tm=-9, kord_tr=9). ``km`` must match ``eta``
    (analytic: 5/10; cam6_l32: 32; fv3_l40: 40; fv3_l64_gfs: 64); a mismatch
    raises in
    :func:`duo_eta_table`, not at construction.
    """
    km: int = 5
    k_split: int = 1
    n_split: int = 8
    hydrostatic: bool = True
    kord_mt: int = 9
    kord_tm: int = -9
    kord_tr: int = 9
    # Storage/compute dtype of the prognostic carry. DEFAULT "float64" is
    # the certified oracle path (byte-identical to every prior run). A
    # COARSE precision policy: "float32" runs the whole step in fp32 (the
    # gates enforce dtype UNIFORMITY, not strict fp64, so an f32 IC flows
    # through). Per-op mixed (fp64 pressure column / energy fixer, fp32
    # elsewhere) is a SEPARATE later increment; this field only selects a
    # single uniform storage dtype. NOTE (2026-08-28): fp32 is NOT yet
    # runnable end-to-end -- the in-phase workspace allocations and grid
    # metrics are still fp64-pinned; those must be threaded to this dtype
    # before an fp32 step passes the uniformity gates. Setting "float32"
    # today fails LOUDLY at the first fp64 workspace, by design.
    storage_dtype: str = "float64"
    #: MOIST coupling (2026-09-24): ``True`` routes the oracle's own
    #: ``zvir = rvgas/rdgas - 1`` with tracer 0 as specific humidity into
    #: the step (virtual temperature in pt_to_theta_v and the remap; the
    #: core arm certified at 1.19e-09 vs the Fortran moist deck) and
    #: builds the MOIST DCMIP16 IC (pt divided by 1 + zvir*q).  ``False``
    #: is the certified adiabatic deck: humidity a passenger.  Selected
    #: automatically by Kessler in the driver (user 2026-09-24), never a
    #: knob there.
    moist: bool = False
    #: Vertical coordinate table (2026-09-27, route A M4): "analytic" is
    #: the certified set_eta_analytic branch (km in {5, 10}, fv_eta.F90:
    #: 334-344); "cam6_l32" is CAM6's L32 hybrid table (CESM2
    #: cam_vcoords_L32_c180105: ak = A*1e5 Pa, bk = B, top 225.5 Pa,
    #: 15 pure-pressure interfaces), km must be 32.  The step reads
    #: ak/bk/ptop generically (no ks); the L32 deck is NOT
    #: Fortran-certified -- rung 4 gates it (rest states, DCMIP16 km=32).
    #: "fv3_l40": source-default FV3 L40 (fv_eta.F90:413-417,759-760);
    #: ptop=5000 Pa, standard var_hi/UKMO hybrid, km must be 40.
    #: "fv3_l64_gfs": FV3's tabulated GFS L64 (fv_eta.F90 case (64),
    #: npz_type 'gfs'; fv_eta.h a64gfs/b64gfs), ptop=20 Pa (0.2 hPa), km
    #: must be 64; the high-top table that reaches ERA5's 1 hPa level.
    #: "dcmip2012_l30": DCMIP 2012 transport grid (App. F.3), km must be
    #: 30; explicitly selected by the DCMIP transport rows only.
    #: "dcmip2012_gw31_l10": DCMIP 2012 test 3-1 grid (App. F.3, constant-N
    #: profile, 10 km lid), km must be 10; selected by that row only.
    #: "sigma": uniform sigma (create_sigma_coordinate(km)) with a fixed
    #: lid at 0.01 p_ref, any km >= 2; selected by the sigma rows only.
    eta: str = "analytic"
    #: fv_mapz.F90:336/:1840 ``fill``: FV3's column borrow (``fillz``) on
    #: every tracer after the vertical remap -- the dycore-internal
    #: positivity of the deck.  The oracle deck pins ``fill=.F.`` (the
    #: certified parity arms), so the DEFAULT stays False; the CAM6 deck
    #: sets it explicitly (decision B3, 2026-10-01).
    fill: bool = False
    #: #2857: local signed KE-to-heat return; False recovers FV3 reference.
    w_limiter_heat_return: bool = True
    #: d_sw5 divergence-damping ORDER and coefficient (sw_core.F90:1811
    #: ``dd8 = (da_min_c*d4_bg)**(nord+1)`` on ``divg_d`` every acoustic
    #: substep): nord=1 is del-4 (CAM6's ldiv4 class, FV3's own default),
    #: nord=2 del-6.  DEFAULTS = the production values, nord=1 with d4_bg
    #: MATCHED to MPAS's ldiv4 by measurement (3.0%/step of a 4-cell
    #: divergent mode; decision B2 2026-10-01, default moved by user
    #: decision 1b 2026-10-02).  The certified oracle deck is
    #: ``ORACLE_DAMPING`` (nord=2, d4_bg=0.12): every oracle-parity
    #: construction pins it explicitly.  ``nord_v`` (vorticity/delp/pt
    #: damping order) is NOT a knob: it is derived FV3's way,
    #: ``min(2, nord)``, in :func:`duo_sw_deck`.
    nord: int = 1
    d4_bg: float = 0.05
    #: Decision B1 (user 2026-10-02, 2a): the MPAS/CAM top-of-model
    #: momentum del-2 sponge ported as an ADDITIVE del-2 on the
    #: divergence (d_sw5 ``d2_bg`` increment) AND the relative vorticity
    #: (a second nord=0 ``del6_vt_flux`` chain in d_sw6), equal
    #: coefficients, no mass/w damping, on top of the del-4/del-6 above.
    #: Profile ``sponge_d2_top * factor**(-k/layers)`` for the top
    #: ``layers`` levels, exactly 0 below (MPAS ``nu_del2 *
    #: factor**((n-k)/n)``, x8 / xsqrt8 on its two layers).  The
    #: coefficient is MATCHED to MPAS's TOTAL top-layer del-2 at 8dx by
    #: measurement (0.0048/step divergent, 0.0049 rotational, C24 dt=150
    #: s; q_review/b1_measurement.md).  ``layers=0`` = OFF (the oracle deck).
    sponge_del2_top_layers: int = 2
    sponge_del2_top_factor: float = 8.0
    sponge_d2_top: float = 0.0016
    #: (Last field: appended so positional construction is unchanged.)
    #: FV3 namelist ``vtdm4`` (``damp_v``: d_sw6 vorticity damping AND the
    #: d_sw1 ``fv_tp_2d`` damping of delp / mass-weighted pt).  ``None``
    #: (DEFAULT) = the FV3 rule ``d4_bg / 3`` resolved in
    #: :func:`duo_sw_deck` (user decision 2026-11-27, see the comment
    #: there); an explicit float overrides it (``ORACLE_DAMPING`` pins 0.12).
    vtdm4: float | None = None
    #: OPTION (user decision 2026-11-27), appended last so positional
    #: construction is unchanged.  ``True`` switches the HYDROSTATIC D-grid
    #: PGF (one_grad_p) from FV3's p**kappa contour to the Lin (1997,
    #: QJRMS 123, sec. 3) log-p contour -- a deliberate departure from
    #: FV3, whose hydrostatic path always uses p**kappa (``use_logp`` is
    #: nonhydrostatic-only).  The D-grid contour cancels when the four
    #: corner geopotentials share one affine relation in the vertical
    #: variable: p**kappa for constant theta, ln p for an isothermal
    #: hydrostatic column, so the option removes the truncation PGF of an
    #: isothermal start over terrain.  DEFAULT False everywhere
    #: (production, AMIP, oracle); only the matrix's cube held_suarez_topo
    #: row turns it on.  The C-grid p_grad_c stays p**kappa either way.
    hydrostatic_logp: bool = False
    #: FV3 namelist ``beta`` (appended after the original fields; USER APPROVED 2026-11-28): the
    #: hydrostatic D-grid PG off-centering, dyn_core.F90:1528
    #: ``grad1_p_update`` -- each acoustic sub-step's PG is
    #: ``(1-beta)*new + beta*previous`` (beta_d = 0 on ``it == 1``).
    #: FV3's own default is 0 (one_grad_p, the oracle decks); at 0 the
    #: C/D acoustic predictor damps gravity waves.  Measured (SW lane,
    #: 2026-11-28): C36 colliding modons (E-E0)/(KE0+APE0) at 1 day
    #: -0.477 -> -0.365; C12 standing P6 gravity mode, KE+APE lost in
    #: 2 h 7.96% -> 3.19%.
    #: ``None`` (DEFAULT) resolves in :func:`resolve_pgrad_beta`:
    #: ``CUBE_PGRAD_BETA`` (0.4) when hydrostatic, 0.0 when not (FV3's
    #: NH beta > 0 arm is split_p_grad, not ported -- an explicit beta > 0
    #: with hydrostatic=False raises).  ``ORACLE_DAMPING`` pins 0.0.
    beta: float | None = None
    #: DIAGNOSTIC (default False = the certified program): fill ``omga``
    #: with the hydrostatic Lagrangian omega before the remap and keep the
    #: pre-remap D-grid winds as ``last_pre_remap`` (``fv_dynamics_step``
    #: ``omega_diag``).  Prognostic fields are unchanged.
    omega_diag: bool = False
    #: FV3 namelist ``d_con`` (appended last): dissipative heating -- the
    #: KE the explicit divergence / vorticity damping (and the additive B1
    #: top sponge) removes is returned to ``pt`` locally (sw_core.F90
    #: d_sw6 heat_source, dyn_core.F90:1754-1777).  0.0 (DEFAULT) = the
    #: certified oracle decks (d_con = 0), bitwise the pre-port step; GFDL
    #: production runs 1.0.  Needs vtdm4 > 1e-4 (dyn_core's n_con = npz
    #: arm), checked at construction.  With ``hydrostatic=False`` the heat
    #: also carries the w damping's (sw_core.F90:1087) and goes through
    #: dyn_core.F90:1779-1801, which needs ``d_con_nh_closure``.
    d_con: float = 0.0
    #: DIAGNOSTIC (default False = the same program): keep the whole
    #: Lagrangian state the step's last vertical remap starts from as
    #: ``last_pre_remap`` (u, v, delp, theta_v as ``pt``, and w / delz on
    #: the NH arm), for per-operator budgets.  Prognostic fields are
    #: unchanged.
    pre_remap_diag: bool = False
    #: ATTRIBUTION SWITCH (default None = the deck's 6, the same program):
    #: FV3's horizontal transport scheme for momentum, vorticity, mass and
    #: heat (hord_mt / hord_vt / hord_dp / hord_tm) -- 5 = the unlimited
    #: scheme with the weakest 2-dx filter, 6 = the deck, 8 = monotone
    #: PPM.  Outside the certified deck; tracers keep the deck's scheme.
    hord_dyn: int | None = None
    #: ``d_con > 0`` with ``hydrostatic=False`` only (RULE 5): width of
    #: the C1 form of dyn_core's heating-rate limiter (dyn_core.F90:1796)
    #: as a fraction of the limit ``|dt/k_split|*1 K/s`` (x0.1, x0.5 on
    #: the top two levels); 0 = the Fortran's hard limit, at most 1.  KNOWN
    #: DIFFERENCE and the withheld-heat output: see
    #: ``fv3_acoustic_3d.apply_dissipative_heating_3d``.
    d_con_limiter_width_frac: float = 0.1
    #: ``d_con > 0`` with ``hydrostatic=False`` only, NO default (the run
    #: must choose; construction raises on None): ``"fortran"`` =
    #: dyn_core.F90:1795-1796 verbatim, which deposits cp/cv = 1.4 times
    #: the heat it is given; ``"energy"`` deposits exactly that heat.
    d_con_nh_closure: str | None = None
    #: Global total-energy correction; production enablement remains an
    #: owner decision. Negative prescribed-flux and moist arms are refused.
    consv_te: float = 0.0
    #: KNOWN DIFFERENCE from non-USE_COND FV3 :985 when True: permit
    #: heating in dry adiabatic NH. False with an active consv_te raises
    #: there, where FV3 silently skips the heating.
    consv_te_adiabatic: bool = False
    #: NH target H=e+lid_pV (review 2026-12-16); False is literal FV3 e.
    consv_te_include_lid: bool = True
    #: legoESM addition (FV3 has none; ``ORACLE_DAMPING`` pins False): every
    #: column keeps an exact total-energy budget over the step.  It ends
    #: with its own energy plus what the shared mass fluxes carried in; what
    #: the wind equations, the damping and the remap lost or made comes back
    #: as heat in that column (``fv3_dynamics.energy_and_head``).  No global
    #: sum, so it is not ``consv_te``; the two exclude each other.
    conserve_energy: bool = True
    #: FV3's ``consv_am`` (off there and in ``ORACLE_DAMPING``): the axial
    #: angular momentum the step lost or made beyond the mountain torque
    #: comes back as a uniform rotation (``conservation.
    #: return_angular_momentum``); 1e-2 m/s in 4 days
    #: at C36 on a baroclinic wave.
    conserve_momentum: bool = True
    #: FV3 namelist ``p_fac``, ``hydrostatic=False`` only: a floor on the
    #: layer's full pressure, as a fraction of its hydrostatic pressure
    #: (nh_utils.F90:1307-1319).  A binding floor changes the thickness and
    #: thus the energy.  When enabled, ``conserve_energy`` offsets that
    #: change with a heat correction in the same column.  The global
    #: ``consv_te`` fixer covers it when enabled (#2769).  KNOWN DIFFERENCE:
    #: 0 (DEFAULT) = no floor; FV3's is 0.05, and at that value the results
    #: are the same bits until a layer falls below 5 % of its hydrostatic
    #: pressure.  At zero or less the thickness is NaN and the run stops,
    #: at any ``p_fac``; FV3 would go on at its floor.
    p_fac: float = 0.0


def resolve_pgrad_beta(config: FV3DuoConfig) -> float:
    """The PG off-centering ``beta`` a config runs with (see the field)."""
    from legoesm.core.fv3_duo_stepper import CUBE_PGRAD_BETA
    if config.beta is None:
        return CUBE_PGRAD_BETA if config.hydrostatic else 0.0
    b = config.beta
    if isinstance(b, bool) or not isinstance(b, (int, float)) \
            or not 0.0 <= float(b) <= 1.0:
        raise ValueError(f"FV3DuoConfig.beta must be None or a float in "
                         f"[0, 1], got {b!r}")
    return float(b)


def duo_sw_deck(*, nord: int, d4_bg: float, vtdm4: float | None = None,
                sponge_del2_top_layers: int = 0,
                sponge_del2_top_factor: float = 8.0, sponge_d2_top: float = 0.0,
                d_con: float = 0.0, hord_dyn: int | None = None,
                d_con_limiter_width_frac: float = 0.1,
                d_con_nh_closure: str | None = None):
    """The duo's ``SWConfig`` deck with the B2 knobs applied: the union of
    the transport deck (``DUO_DECK_CFG``) and the tail deck
    (``DUO_TAIL_CFG``) -- disjoint except for the three keys they share
    at equal values -- so ONE static config reaches every phase (the
    transport phase gates the divgd exchange on ``nord``, dyn_core.F90:652,
    the tail reads ``d4_bg``).  At the deck values this is the config the
    phases build for ``cfg=None``, so the step is unchanged there
    (``vtdm4=0.12`` must then be passed explicitly: ``ORACLE_DAMPING``).

    ``nord_v`` and ``damp_v`` follow FV3's rules (user decision
    2026-11-27): ``nord_v = min(2, nord)``; ``damp_v = vtdm4``, with
    ``vtdm4=None`` resolved to ``d4_bg / 3``."""
    from legoesm.core.fv3_duo_stepper import SWConfig
    from legoesm.core.fv3_native_dsw_phase_3d import DUO_DECK_CFG
    from legoesm.core.fv3_native_dsw_tail_3d import DUO_TAIL_CFG
    shared = {k for k in DUO_DECK_CFG if k in DUO_TAIL_CFG
              and DUO_DECK_CFG[k] != DUO_TAIL_CFG[k]}
    if shared:
        raise ValueError(f"duo transport/tail decks disagree on {shared}")
    if int(nord) not in (0, 1, 2, 3):
        raise ValueError(f"nord must be in 0..3 (sw_core del-nord), got {nord}")
    if not (np.isfinite(d4_bg) and d4_bg >= 0.0):
        raise ValueError(f"d4_bg must be finite and >= 0, got {d4_bg}")
    # "FV3 rules" for the vorticity / delp / pt damping (USER DECISION
    # 2026-11-27, option A of the rest_state_topo diagnosis):
    #   (1) nord_v = min(2, nord)         -- dyn_core.F90:757
    #       ``nord_v(k) = min(2, flagstruct%nord)``; production nord=1
    #       -> nord_v=1 (del-4), oracle nord=2 -> nord_v=2 (del-6).
    #   (2) vtdm4 = d4_bg / 3 when not given -- FV3 namelist doc for vtdm4
    #       (GFDL fv_arrays.F90): it "should be less than that of d4_bg",
    #       first guess ~1/3 of d4_bg; production d4_bg=0.05 -> 0.0167.
    #       dyn_core.F90:762 ``damp_vt(k) = flagstruct%vtdm4  ! for delp,
    #       delz, and vorticity``.
    # The previous deck carried the reference deck's values verbatim
    # (C96.nh.case-13.alpha0.duo.hord6 input.nml: vtdm4=0.12, nord=2,
    # d4_bg=0.12, with ``!vtdm4=0.03`` commented out) into the production
    # nord=1 / d4_bg=0.05 deck, i.e. del-6 at 0.12 = 2.4x d4_bg.  Because
    # damp_v also diffuses delp and MASS-WEIGHTED pt along the
    # terrain-following levels (d_sw1 ``fv_tp_2d(..., damp_c=damp_v)`` ->
    # deln_flux), that gave 6.8 m/s spurious wind after 1 d on the DCMIP
    # 2012 rest-state-over-mountain case (C36 L32, h0=2 km); option A
    # gives ~2.1 m/s (scratch attribution: pt-damping off alone -> 2.1).
    nord_v = min(2, int(nord))
    if vtdm4 is None:
        vtdm4 = float(d4_bg) / 3.0
    if not (np.isfinite(vtdm4) and vtdm4 >= 0.0):
        raise ValueError(f"vtdm4 must be finite and >= 0, got {vtdm4}")
    if hord_dyn not in (None, 5, 6, 8):
        raise ValueError(f"hord_dyn must be None, 5, 6 or 8, got {hord_dyn!r}")
    hords = ({} if hord_dyn is None else
             {k: int(hord_dyn) for k in ("hord_mt", "hord_vt", "hord_tm", "hord_dp")})
    deck = SWConfig.from_mapping({
        **DUO_DECK_CFG, **DUO_TAIL_CFG, **hords, "nord": int(nord), "d4_bg": float(d4_bg),
        "nord_v": nord_v, "damp_v": float(vtdm4),
        "sponge_del2_top_layers": int(sponge_del2_top_layers),
        "sponge_del2_top_factor": float(sponge_del2_top_factor),
        "sponge_d2_top": float(sponge_d2_top), "d_con": float(d_con),
        "d_con_limiter_width_frac": d_con_limiter_width_frac,
        "d_con_nh_closure": d_con_nh_closure})
    if deck.sponge_del2_top_layers > 0 and deck.sponge_d2_top > 0.0 and deck.dddmp != 0.0:
        # d_sw5 takes max(d2_bg, dddmp*|vort|): a Smagorinsky del-2 would
        # swallow the sponge increment unevenly; the duo deck runs dddmp=0.
        raise ValueError("the top del-2 sponge needs dddmp == 0 on the deck, "
                         f"got dddmp={deck.dddmp}")
    return deck


def duo_eta_table(eta: str, km: int):
    """``(ak [Pa], bk, ptop [Pa])`` for :class:`FV3DuoConfig.eta`.

    ``"fv3_l40"``: exact default FV3 km40 data, see
    ``legoesm.core.fv3_native_eta`` (Zenodo 8327578, archive md5
    25b2f54c0a807275e1c4edf4aa41a197; tools/fv_eta.F90:413-417,759-760).
    ``"fv3_l64_gfs"``: exact FV3 km64 ``npz_type='gfs'`` data (same
    archive; tools/fv_eta.F90 ``case (64)``, tools/fv_eta.h
    ``a64gfs``/``b64gfs``), lid at 20 Pa, 24 pure-pressure interfaces.
    ``"analytic"``: :func:`set_eta_analytic` (km in {5, 10}, raises
    otherwise).  ``"cam6_l32"``: the CAM6 L32 interface table, km == 32;
    the top 15 interfaces are pure pressure (bk exactly 0.0, so
    ``pe = ak + bk*ps`` is ps-independent there without any ``ks``
    branch -- gated by a test that perturbs ps).
    ``"dcmip2012_l30"``: the DCMIP 2012 transport grid
    (:func:`legoesm.grids.vertical.dcmip2012_transport_eta_table`), km ==
    30, fixed lid at ~25.5 kPa; selected explicitly by the DCMIP 2012
    transport matrix rows only.
    ``"dcmip2012_gw31_l10"``: the DCMIP 2012 test 3-1 grid
    (:func:`legoesm.grids.vertical.dcmip2012_gw31_eta_table`), km == 10,
    fixed lid at ~273.8 hPa; selected explicitly by that matrix row only.
    ``"sigma"``: the matrix sigma rows' coordinate
    (``create_sigma_coordinate(km)``, uniform, sigma_top 0.01, built in
    float64) as a fixed-lid FV3 table
    (:func:`legoesm.grids.vertical.fv3_sigma_eta_table`: ak = 0, bk =
    sigma below the lid ptop = 0.01 p_ref), any km >= 2.
    """
    if eta == "fv3_l40":
        from legoesm.core.fv3_native_eta import FV3_L40_AK, FV3_L40_BK
        if km != 40:
            raise ValueError(f"FV3DuoConfig(eta='fv3_l40') is the 40-level table; got km={km}")
        ak = np.asarray(FV3_L40_AK, dtype=np.float64)
        bk = np.asarray(FV3_L40_BK, dtype=np.float64)
        return ak, bk, float(ak[0])
    if eta == "fv3_l64_gfs":
        from legoesm.core.fv3_native_eta import FV3_L64_GFS_AK, FV3_L64_GFS_BK
        if km != 64:
            raise ValueError(
                f"FV3DuoConfig(eta='fv3_l64_gfs') is the 64-level table; got km={km}")
        ak = np.asarray(FV3_L64_GFS_AK, dtype=np.float64)
        bk = np.asarray(FV3_L64_GFS_BK, dtype=np.float64)
        return ak, bk, float(ak[0])
    if eta == "analytic":
        ak, bk, ptop, _ks = set_eta_analytic(km)
        return np.asarray(ak, dtype=np.float64), np.asarray(bk, dtype=np.float64), float(ptop)
    if eta == "cam6_l32":
        from legoesm import constants
        from legoesm.grids.vertical import CAM6_L32_HYAI, CAM6_L32_HYBI
        if km != 32:
            raise ValueError(
                f"FV3DuoConfig(eta='cam6_l32') is the 32-level table; got "
                f"km={km}")
        ak = np.asarray(CAM6_L32_HYAI, dtype=np.float64) * constants.p_ref
        bk = np.asarray(CAM6_L32_HYBI, dtype=np.float64)
        return ak, bk, float(ak[0])
    if eta == "dcmip2012_l30":
        # explicitly selected only (DCMIP 2012 transport rows); the
        # production default table is untouched
        from legoesm.grids.vertical import dcmip2012_transport_eta_table
        if km != 30:
            raise ValueError(
                f"FV3DuoConfig(eta='dcmip2012_l30') is the 30-level table; "
                f"got km={km}")
        ak, bk, ptop = dcmip2012_transport_eta_table(30)
        return ak, bk, ptop
    if eta == "dcmip2012_gw31_l10":
        # explicitly selected only (DCMIP 2012 test 3-1 row)
        from legoesm.grids.vertical import dcmip2012_gw31_eta_table
        if km != 10:
            raise ValueError(
                f"FV3DuoConfig(eta='dcmip2012_gw31_l10') is the 10-level "
                f"table; got km={km}")
        return dcmip2012_gw31_eta_table(10)
    if eta == "sigma":
        # explicitly selected only (the matrix's sigma-labelled rows)
        import jax.numpy as jnp
        from legoesm.core.conservation import conservation_accumulator
        from legoesm.grids.vertical import (
            create_sigma_coordinate, fv3_sigma_eta_table)
        if km < 2:
            raise ValueError(f"FV3DuoConfig(eta='sigma') needs km >= 2; "
                             f"got km={km}")
        sig = create_sigma_coordinate(km, dtype=conservation_accumulator())
        return fv3_sigma_eta_table(np.asarray(sig.sigma_half, dtype=np.float64))
    raise ValueError(
        f"FV3DuoConfig.eta={eta!r}: expected 'analytic', 'cam6_l32', "
        f"'fv3_l40', 'fv3_l64_gfs', 'dcmip2012_l30', 'dcmip2012_gw31_l10' "
        f"or 'sigma'")


def lon_modulated_tracer(sphum, agrid_lon, n: int, ng: int, iq: int):
    """``sphum * (1 + 0.5 sin(iq * lon))`` on the compute window of one
    padded face array; halos untouched (zero, as sphum's are)."""
    cs = slice(ng, ng + n)
    q = np.array(sphum, dtype=np.float64)
    lon = np.asarray(agrid_lon, dtype=np.float64)[cs, cs]
    q[cs, cs, :] *= (1.0 + 0.5 * np.sin(iq * lon))[:, :, None]
    return q


class FV3DuoDynamicsModel:
    """One ``fv_dynamics`` outer step per ``step(state, dt)`` call.

    Constructed on a :class:`legoesm.grids.factory.FV3DuoGridBundle`
    (never a plain cubed-sphere grid — the duo halo tables and bounded
    gridstructs live only in the bundle).  The jitted step is built ONCE
    here; ``dt`` is the only dynamic deck quantity (``bdt``), so a new
    ``dt`` does not recompile.
    """

    def __init__(self, grid, config: FV3DuoConfig | None = None, *,
                 step_out_shardings=None, step_spmd_mesh=None,
                 step_face_batched: bool = True,
                 step_windows=None):
        # step_windows: ENGINEERING knob (M6, the tiled port) -- (kt, pad)
        # runs the step on 6*kt*kt sub-face WINDOWS (fv3_duo_windows,
        # padded partition, kt | m_a) instead of six faces: with
        # step_spmd_mesh a (6, kt, kt) tile mesh, one window per device
        # (fv3_duo_window_spmd); without a mesh, the single-device window
        # arm (every exchange through the flat impl).  The kernels are
        # the certified ones vmapped over the windows (batched arm
        # forced); the state bundle is WINDOW-stacked (to_windows /
        # to_flat convert).  Selects no scientific configuration: bitwise
        # against the face-sharded flat step (jobs 9632470-3).  None keeps
        # the certified six-face path byte-identical.
        # step_face_batched: ENGINEERING knob (face-batching ladder) --
        # routes the 3-D phases' per-face AND per-level loops through
        # their vmapped arms (batched==loop gated at rtol 1e-13 per
        # phase). Selects no scientific configuration.  Default True
        # (user decision 2026-09-30): the loop arm traces every kernel
        # 6*km times and cannot be compiled at km=32 on CPU ("LLVM
        # ERROR: Unable to allocate section memory!", 75 GB), while the
        # batched arm compiles in 125 s / 3.1 GB (eb4ca7c06).  False
        # keeps the certified loop trace for parity work.
        # step_out_shardings: ENGINEERING knob -- ONE jax.sharding.Sharding
        # applied to each face-stacked output leaf (state/press/q/omga/nh;
        # NOT a jit out_shardings pytree prefix).  It selects no scientific
        # configuration; sharding can move last-bit float results via
        # reduction/fusion order (measured 4e-15 rel, inside the parity
        # gate).  Default None = the unconstrained jit the certified lane
        # always used. SPMD callers pin the face sharding here because an
        # unconstrained jit resolves sharded-input outputs REPLICATED
        # (measured, spmd_face_shard_parity 2026-08-24) and a stepping
        # loop then decays after one step.
        # step_spmd_mesh: ENGINEERING knob (M3) -- a jax.sharding.Mesh
        # with one 'face' axis.  When set, the jitted step's halo
        # exchanges route through the O(halo) shard_map ring built on
        # that mesh (bitwise-equal to the certified exchanges,
        # test_fv3_duo_spmd), instead of leaving the face-stacked
        # gathers to GSPMD.  Selects no scientific configuration.
        # Default None = the certified single-device trace, byte-
        # identical.  SPMD callers (spmd_face_shard_parity --ring) pass
        # BOTH knobs -- the mesh for the interior exchanges and
        # step_out_shardings for the output boundary; they are not
        # coupled here.
        if config is None:
            config = FV3DuoConfig()
        if not isinstance(config, FV3DuoConfig):
            raise TypeError(
                f"FV3DuoDynamicsModel: config must be an FV3DuoConfig, got "
                f"{type(config).__name__}")
        # COARSE precision policy (2026-08-28): the whole step runs uniformly
        # in ``storage_dtype`` (state, metrics, halo tables, workspaces); the
        # uniformity gates (require_uniform_float_jax) refuse a mixture.
        # fp64 is the certified default.
        # Normalise once (np.dtype gives a loud ValueError on a bad
        # string, not a silent mismatch later). self._storage_dtype is the
        # single source of truth the per-step boundary guard checks the
        # incoming carry against.
        self._storage_dtype = np.dtype(config.storage_dtype)
        if self._storage_dtype not in (np.float32, np.float64):
            raise NotImplementedError(
                f"fv3_duo storage_dtype={config.storage_dtype!r}: only "
                f"'float32' (coarse fp32) and 'float64' (certified default) "
                f"are wired. A true per-op MIXED mode (fp64 pressure column "
                f"/ energy fixer, fp32 elsewhere) is a later increment.")
        for attr in ("ctx_np", "ctx_jax", "n", "ng"):
            if not hasattr(grid, attr):
                raise TypeError(
                    f"FV3DuoDynamicsModel: grid must be an FV3DuoGridBundle "
                    f"(legoesm.grids.factory.create_fv3_duo_grid), got "
                    f"{type(grid).__name__} without {attr!r}")
        _dc = config.d_con
        if isinstance(_dc, bool) or not isinstance(_dc, (int, float)) \
                or not 0.0 <= float(_dc) <= 1.0:
            raise ValueError(f"FV3DuoConfig.d_con must be a float in "
                             f"[0, 1], got {_dc!r}")
        if float(_dc) > 1.0e-5:
            # dyn_core's n_con = npz needs vtdm4 > 1e-4 (:323-324); the
            # d2_bg_k1/k2 arms are not ported
            _vt = (config.d4_bg / 3.0 if config.vtdm4 is None
                   else config.vtdm4)
            if not config.hydrostatic and \
                    config.d_con_nh_closure not in D_CON_NH_CLOSURES:
                raise ValueError(
                    f"FV3DuoConfig.d_con > 0 with hydrostatic=False needs "
                    f"d_con_nh_closure in {D_CON_NH_CLOSURES} (no default: "
                    f"'fortran' deposits cp/cv times the heat, 'energy' "
                    f"exactly the heat), got {config.d_con_nh_closure!r}")
            validate_d_con_limiter_width_frac(
                "FV3DuoConfig.d_con_limiter_width_frac",
                config.d_con_limiter_width_frac)
            if not _vt > 1.0e-4:
                raise NotImplementedError(
                    f"FV3DuoConfig.d_con > 0 needs vtdm4 > 1e-4 (n_con = "
                    f"npz, dyn_core.F90:323-324), got {_vt}")
        if config.kord_tm >= 0:
            raise ValueError(
                f"kord_tm={config.kord_tm} must be NEGATIVE: a positive "
                f"kord_tm selects the remap-theta_v-in-linear-p operator "
                f"(fv_mapz.F90:495-501), which the certified lane does not "
                f"port. The pinned deck runs kord_tm=-9.")
        _kords = (config.kord_mt, config.kord_tm, config.kord_tr)
        if _kords != (9, -9, 9):
            raise ValueError(
                f"(kord_mt, kord_tm, kord_tr)={_kords} is outside the "
                f"certified deck: the duo-lane certification (full-step "
                f"oracle parity) is DECK-PINNED to (9, -9, 9). Other remap "
                f"orders would run OUTSIDE the certified configuration "
                f"(or fail only at the first remap, step 1), so they are "
                f"refused at construction.")
        if config.k_split < 1 or config.n_split < 1:
            raise ValueError(
                f"k_split={config.k_split} / n_split={config.n_split} must "
                f"both be >= 1 (fv_dynamics.F90:451 / dyn_core.F90:337).")
        ak, bk, ptop = duo_eta_table(config.eta, config.km)

        self.grid = grid
        self.config = config
        # Retained (not just consumed) so a multi-process restart loader
        # can reconstruct GSPMD-sharded arrays against the EXACT sharding
        # object the compiled step uses, instead of an independently
        # rebuilt "similar" one that could drift in mesh/device order
        # (codex MAJOR, mp-driver-io design review 2026-08-27).
        self.step_spmd_mesh = step_spmd_mesh
        # The grid bundle's ctx_jax was built WITHOUT a mesh; a ring-
        # enabled context is rebuilt here from ctx_np rather than
        # mutating the shared bundle's tables in place (the tables hash
        # by identity as a STATIC jit arg, so mutating them under an
        # already-traced certified step would leave a stale cache).
        # Context dtype (fp32/mixed increment 2): the grid metrics are fp64
        # host constants; for a coarse fp32 run they must be cast to the
        # storage dtype or they promote the f32 state back to f64 (and trip
        # the uniformity gates). Rebuild the context at storage_dtype when
        # it is not fp64. For the certified fp64 default we keep the shared
        # grid.ctx_jax verbatim (no rebuild -> byte-identical). A ring
        # (spmd_mesh) run already rebuilds; it now also carries the dtype.
        _fp32 = self._storage_dtype == np.float32
        _ctx_dtype = jnp.float32 if _fp32 else None   # None = uncast f64
        self.window_layout = None
        self._window_comm = None
        self._window_sharding = None
        if step_windows is not None:
            from legoesm.core.fv3_duo_stepper import (
                build_jax_duo_stepper_context,
            )
            if _fp32:
                raise NotImplementedError(
                    "step_windows with storage_dtype float32: the tiled "
                    "lane is fp64-only (scope: fp32 on the tiled lane is "
                    "out of scope)")
            kt, pad = (int(v) for v in step_windows)
            # a FRESH context: the window comm rides on its tables, and
            # the shared grid bundle's tables must not be mutated
            flat_ctx = build_jax_duo_stepper_context(grid.ctx_np)
            if step_spmd_mesh is not None:
                from legoesm.grids.fv3_duo_window_spmd import (
                    attach_window_spmd_comm)
                if tuple(step_spmd_mesh.devices.shape) != (6, kt, kt):
                    raise ValueError(
                        f"step_windows kt={kt} needs a (6, {kt}, {kt}) "
                        f"mesh, got {tuple(step_spmd_mesh.devices.shape)}")
                self._ctx_jax, self._window_comm = attach_window_spmd_comm(
                    flat_ctx, step_spmd_mesh, pad)
                self._window_sharding = self._window_comm.sharding
                if step_out_shardings is None:
                    step_out_shardings = self._window_sharding
            else:
                from legoesm.grids.fv3_duo_windows import attach_window_comm
                self._ctx_jax, self._window_comm = attach_window_comm(
                    flat_ctx, kt, pad, "padded")
            self._flat_ctx_jax = flat_ctx
            self.window_layout = self._window_comm.lay
            step_face_batched = True
            # the window ctx's n_w and the vertical extent must not
            # collide: to_windows/to_flat classify horizontal axes by
            # extent (fv3_duo_windows.horizontal_axes) and a km+1 inside
            # [n, m_a+1] would be ambiguous -- refuse HERE, not deep in
            # the IC (codex 2026-09-05; only toy grids can trigger it)
            if grid.n <= config.km + 1 <= grid.n + 2 * grid.ng + 1:
                raise NotImplementedError(
                    f"step_windows: km+1 = {config.km + 1} lies inside the "
                    f"horizontal extent range [{grid.n}, "
                    f"{grid.n + 2 * grid.ng + 1}] of C{grid.n}; the window "
                    f"layout cannot tell levels from a horizontal axis")
        elif step_spmd_mesh is None and not _fp32:
            self._ctx_jax = grid.ctx_jax
        else:
            from legoesm.core.fv3_duo_stepper import (
                build_jax_duo_stepper_context,
            )
            self._ctx_jax = build_jax_duo_stepper_context(
                grid.ctx_np, spmd_mesh=step_spmd_mesh, dtype=_ctx_dtype)
        # recorded AFTER the window default so a caller (the multiprocess
        # driver) reads the sharding the step was actually built with
        self.step_out_shardings = step_out_shardings
        # ak/bk (eta coefficients) enter p_var alongside delp -> they must
        # be the storage dtype too. fp64 default is byte-identical.
        self._ak = np.asarray(ak, dtype=self._storage_dtype)
        self._bk = np.asarray(bk, dtype=self._storage_dtype)
        self._ptop = float(ptop)
        # The resolved NH deck runs W_LIMITER=T (fv_mapz.F90:368); the core
        # refuses hydrostatic=False without an explicit choice.
        from legoesm.core.sponge import del2_sponge_additive
        del2_sponge_additive(config.km, config.sponge_del2_top_layers,
                          config.sponge_del2_top_factor, config.sponge_d2_top)
        self._step_fn = make_fv_dynamics_step_jit(
            self._ctx_jax, config.km,
            k_split=config.k_split, n_split=config.n_split,
            cfg=duo_sw_deck(
                nord=config.nord, d4_bg=config.d4_bg, vtdm4=config.vtdm4,
                sponge_del2_top_layers=config.sponge_del2_top_layers,
                sponge_del2_top_factor=config.sponge_del2_top_factor,
                sponge_d2_top=config.sponge_d2_top, d_con=config.d_con,
                hord_dyn=config.hord_dyn,
                d_con_limiter_width_frac=config.d_con_limiter_width_frac,
                d_con_nh_closure=config.d_con_nh_closure),
            ptop=self._ptop, ak=self._ak, bk=self._bk,
            akap=FV3_KAPPA, cp_air=FV3_CP_AIR,
            kord_mt=config.kord_mt, kord_tm=config.kord_tm,
            kord_tr=config.kord_tr,
            hydrostatic=config.hydrostatic,
            w_limiter=(None if config.hydrostatic else True),
            w_limiter_heat_return=config.w_limiter_heat_return,
            p_fac=config.p_fac,
            out_shardings=step_out_shardings,
            batched=step_face_batched,
            zvir=self.zvir, sphum_index=(0 if config.moist else None),
            consv_te=config.consv_te,
            consv_te_adiabatic=config.consv_te_adiabatic,
            consv_te_include_lid=config.consv_te_include_lid,
            conserve_energy=config.conserve_energy,
            rotation=(cube_rotation(grid.ctx_np)
                      if config.conserve_momentum else None),
            fill=config.fill, omega_diag=config.omega_diag,
            pre_remap_diag=config.pre_remap_diag,
            hydrostatic_logp=config.hydrostatic_logp,
            beta=resolve_pgrad_beta(config),
        )
        #: the D-grid ``u``/``v`` the last step handed its remap
        #: (``omega_diag`` only; None otherwise)
        self.last_pre_remap = None
        # d_con > 0, hydrostatic=False: heat the rate limiter withheld in the
        # last step or segment, per column (net, sum of magnitudes; Pa m2/s2)
        self.last_heat_withheld = None
        self.step_face_batched = bool(step_face_batched)

    @property
    def ak(self) -> np.ndarray:
        """Hybrid ``ak`` interface coefficients [Pa], ``(km+1,)``."""
        return self._ak

    @property
    def bk(self) -> np.ndarray:
        """Hybrid ``bk`` interface coefficients, ``(km+1,)``."""
        return self._bk

    @property
    def ptop(self) -> float:
        """Model-top pressure [Pa] (``ak[0]``)."""
        return self._ptop

    @property
    def zvir(self) -> float:
        """``rvgas/rdgas - 1`` with the oracle's gas constants when the
        deck is moist (atmosphere.F90:156-161), else exactly 0.0."""
        return (FV3_RVGAS / FV3_RDGAS - 1.0) if self.config.moist else 0.0

    # ------------------------------------------------------------------
    # DycoreProtocol
    # ------------------------------------------------------------------

    def _validate_state(self, state, *, where: str) -> None:
        """Validate bundle keys and boundary storage_dtype uniformity."""
        if not isinstance(state, dict) or set(state) != set(
                FV3_DUO_STATE_KEYS):
            got = sorted(state) if isinstance(state, dict) else type(
                state).__name__
            raise ValueError(
                f"{where}: state must be a dict with keys "
                f"{sorted(FV3_DUO_STATE_KEYS)}, got {got}. Build it with "
                f"dcmip16_initial_state().")
        # BOUNDARY dtype guard (2026-08-28, triple-review fix): the phase
        # gates now check dtype UNIFORMITY, not strict fp64, so a
        # uniformly-f32 carry fed to an fp64-configured run would sail
        # through them and run SILENTLY in f32 -- the exact
        # "lost bits before step 1" bug the old strict gate caught
        # incidentally. The relocated protection lives HERE: every inexact
        # leaf of the incoming bundle MUST equal the configured storage
        # dtype (symmetric -- also blocks a silent f64->f32 upcast for a
        # future fp32 run). Host-side aval read, no device work, so the
        # certified fp64 step stays byte-identical. `raise`, never
        # `assert` (elidable under -O). Non-inexact leaves (int indices,
        # bool masks) are skipped.
        for leaf in jax.tree_util.tree_leaves(state):
            _ldt = getattr(leaf, "dtype", None)   # NOT `dt` -- that is the
            if _ldt is not None and jnp.issubdtype(_ldt, jnp.inexact) \
                    and np.dtype(_ldt) != self._storage_dtype:  # timestep arg
                raise TypeError(
                    f"{where}: a state leaf is {np.dtype(_ldt)} "
                    f"but the configured storage_dtype is "
                    f"{self._storage_dtype} -- refusing a silent precision "
                    f"change. Cast the bundle to storage_dtype (a stray "
                    f"float32 IC, e.g. a bare jnp.zeros or a restart read, "
                    f"is the usual cause).")

    def step(self, state, dt):
        """Advance the bundled pytree by ``dt`` seconds (one fv_dynamics
        call: ``k_split`` remaps over ``k_split * n_split`` acoustic
        sub-steps).  Pure ``state -> state``; the input bundle is not
        mutated.

        Per-step HOST SYNC: ``check_nsplt_schedule`` inspects a concrete
        output scalar (``np.asarray`` + ``bool``), so every ``step`` call
        carries one device-to-host transfer that acts as a completion
        barrier -- the step is jitted but NOT async-dispatch-pipelined.
        For multi-step device-resident execution with one sync per segment,
        use :meth:`make_segment_fn`."""
        self._validate_state(state, where="FV3DuoDynamicsModel.step")
        out = self._step_fn(state["state"], state["press"], state["q"],
                            dt, state["omga"], state["nh"])
        # C5, on concrete outputs OUTSIDE jit: an nsplt above NSPLT_MAX
        # would otherwise under-advect the tracers silently.
        check_nsplt_schedule(out)
        # the resolved per-level sub-cycle schedule of this step, kept for
        # instruments (the rank ladder prints it per rank: under
        # jax.distributed it must be identical on every process)
        self.last_nsplt = np.asarray(out["nsplt"])
        self.last_pre_remap = out.get("pre_remap")
        self.last_heat_withheld = out.get("heat_limiter_removed")
        if out["pt_units"] != "K":
            # unreachable while km in {5,10} (> REMAP_MIN_NPZ = 4), but a
            # future km table below 5 would hand back theta_v — fail loudly.
            raise RuntimeError(
                f"fv_dynamics left pt in {out['pt_units']!r}, not K — the "
                f"remap did not run (km <= 4?); this wrapper's state "
                f"contract is temperature.")
        return {k: out[k] for k in FV3_DUO_STATE_KEYS}

    def make_segment_fn(self, n_steps: int, dt: float, *,
                        donate_state: bool = False):
        """Return ``segment(state) -> state`` advancing ``n_steps`` dynamics
        steps inside ONE compiled ``jax.lax.scan`` with a sticky in-graph
        ``nsplt`` overflow flag checked ONCE at segment exit.

        Eliminates the per-step host sync of :meth:`step` while preserving
        the C5 fail-closed ``check_nsplt_schedule`` guard: if ANY step in
        the segment exceeds ``NSPLT_MAX``, the sticky flag stays ``True``
        and ``segment`` raises ``ValueError`` before returning the state.

        ``segment.raw(state) -> (state, nsplt_exceeded, max_nsplt, last_pre_remap)``
        exposes the un-jitted, non-donating scan for ``jax.grad`` callers;
        with ``d_con`` on the nonhydrostatic core the last entry also holds
        ``heat_limiter_removed``.  The heat entries are sums over the segment,
        the pre-remap state is the last step's.
        ``donate_state=True`` is for forward-only runs where the caller
        treats the input bundle as consumed.
        """
        n_s = int(n_steps)
        if n_s < 1:
            raise ValueError(
                f"FV3DuoDynamicsModel.make_segment_fn: n_steps must be >= 1, "
                f"got {n_steps!r}")
        dt_f = float(dt)
        if dt_f <= 0.0:
            raise ValueError(
                f"FV3DuoDynamicsModel.make_segment_fn: dt must be > 0, "
                f"got {dt!r}")

        diag = self.config.omega_diag or self.config.pre_remap_diag

        def _one_step(st):
            out = self._step_fn(
                st["state"], st["press"], st["q"],
                dt_f, st["omga"], st["nh"],
            )
            if out["pt_units"] != "K":
                raise RuntimeError(
                    f"fv_dynamics left pt in {out['pt_units']!r}, not K "
                    "— the remap did not run (km <= 4?); this wrapper's "
                    "state contract is temperature.")
            nxt = {k: out[k] for k in FV3_DUO_STATE_KEYS}
            step_exc = jnp.asarray(out["nsplt_exceeded"], dtype=jnp.bool_)
            step_ns = jnp.asarray(out["nsplt"], dtype=jnp.int32)
            pre_remap = out.get("pre_remap") if diag else None
            if "heat_limiter_removed" in out:
                pre_remap = {**(pre_remap or {}),
                             "heat_limiter_removed": out["heat_limiter_removed"]}
            return nxt, step_exc, step_ns, pre_remap

        def _raw_segment(state):
            # Step 0 runs before lax.scan so optional None leaves (omga=None,
            # or nh=None on nonhydrostatic runs) normalize to their concrete
            # array pytree structure before entering the scan carry.
            st0, exc0, ns0, pre0 = _one_step(state)
            if n_s == 1:
                return st0, exc0, ns0, pre0

            def _scan_body(carry, _):
                st, exceeded, max_nsplt, prev_pre = carry
                nxt, step_exc, step_ns, pre = _one_step(st)
                if pre is not None:
                    pre = {**pre, **{k: prev_pre[k] + pre[k] for k in
                                     ("heat_limiter_removed", "heat_budget") if k in pre}}
                return (
                    nxt,
                    jnp.logical_or(exceeded, step_exc),
                    jnp.maximum(max_nsplt, step_ns),
                    pre,
                ), None

            (final_state, any_exceeded, max_nsplt, last_pre), _ = jax.lax.scan(
                _scan_body, (st0, exc0, ns0, pre0), xs=None, length=n_s - 1,
            )
            return final_state, any_exceeded, max_nsplt, last_pre

        jit_kw: dict = {}
        if donate_state:
            jit_kw["donate_argnums"] = (0,)
        if self.step_out_shardings is not None:
            jit_kw["out_shardings"] = (self.step_out_shardings, None, None, None)
        compiled_seg = jax.jit(_raw_segment, **jit_kw)

        def segment(state):
            self._validate_state(
                state, where="FV3DuoDynamicsModel.make_segment_fn")
            final_state, any_exceeded, max_nsplt, last_pre = compiled_seg(state)
            check_nsplt_schedule(
                {"nsplt_exceeded": any_exceeded, "nsplt": max_nsplt}
            )
            # Per-level maximum nsplt across the segment; last_pre_remap is the
            # final step's pre-remap diagnostic when one is asked for, else None.
            self.last_nsplt = np.asarray(max_nsplt)
            self.last_pre_remap = last_pre if diag else None
            self.last_heat_withheld = (last_pre or {}).get("heat_limiter_removed")
            return final_state

        segment.raw = _raw_segment
        segment.n_steps = n_s
        segment.dt = dt_f
        segment.donate_state = bool(donate_state)
        return segment

    # ------------------------------------------------------------------
    # Initial condition (slice 1: DCMIP16 baroclinic wave only)
    # ------------------------------------------------------------------

    def dcmip16_initial_state(self, *, do_pert: bool = True,
                              use_dcmip2016_perturbation: bool = False,
                              n_tracers: int = 1,
                              terminator: bool = False) -> dict:
        """The DCMIP16_BC (test_case = -13 / -12) bundle on this grid.

        ``terminator=True`` appends the oracle's own DCMIP16 terminator
        pair ``cl, cl2`` (``dcmip16_terminator_six_face``) AFTER the
        ``n_tracers`` list -- the same nonzero, longitude-dependent
        passengers the Fortran cold start fills when its field_table lists
        them, so a run can be scored tracer-for-tracer against that deck.

        ``n_tracers > 1`` appends passenger tracers ``iq = 1..n-1`` built
        as ``sphum * (1 + 0.5 sin(iq * lon))`` on the compute window (halos
        stay zero, like sphum's).  sphum itself is zonally symmetric, so a
        longitude-shifted copy would be the SAME field; the modulation is
        what makes tracer ``iq`` distinguishable from tracer 0 and from
        every other ``iq`` -- an index swap or a dropped tracer in the
        sharded transport shows up, a copy would not.  Every extra tracer
        is strictly positive where sphum is.

        ``sphum`` rides as a PASSENGER tracer (the lane advects it;
        ``zvir`` stays 0 so it never feeds back).  Pressures come from
        the lane's own ``p_var`` (hydro or NH per the config), which is
        the ONLY producer of the ``pkz`` the first ``pt -> theta_v``
        conversion divides by.  The NH carry is prebuilt here so every
        subsequent ``step`` call is ONE compiled program (an ``nh=None``
        first call would compile a second, carry-building variant).
        """
        cfg = self.config
        st6, sphum6 = dcmip16_bc_six_face_state(
            self.grid.ctx_np, self._ak, self._bk, cfg.km,
            hydrostatic=cfg.hydrostatic, do_pert=do_pert,
            use_dcmip2016_perturbation=use_dcmip2016_perturbation, zvir=self.zvir)
        jstate = state_3d_to_jax(st6)
        n, ng = self.grid.n, self.grid.ng
        flat_ctx = (self._flat_ctx_jax if self.window_layout is not None
                    else self._ctx_jax)
        if cfg.hydrostatic:
            press = p_var_hydrostatic(
                jstate["delp"], ptop=self._ptop, akap=FV3_KAPPA,
                n=n, ng=ng, km=cfg.km)
            nh = None
        else:
            press = p_var_nonhydrostatic(
                jstate["delp"], jstate["delz"], jstate["pt"],
                ptop=self._ptop, akap=FV3_KAPPA, n=n, ng=ng, km=cfg.km)
            nh = build_nh_carry(flat_ctx, cfg.km, flat_ctx.hs6)
        q = [jnp.asarray(np.stack(sphum6))]
        if n_tracers < 1:
            raise ValueError(f"n_tracers must be >= 1, got {n_tracers}")
        for iq in range(1, n_tracers):
            q.append(jnp.asarray(np.stack([
                lon_modulated_tracer(
                    sphum6[t], self.grid.ctx_np["gs6"][t]["agrid_lon"],
                    n, ng, iq)
                for t in range(6)])))
        if terminator:
            pairs = dcmip16_terminator_six_face(self.grid.ctx_np, cfg.km)
            for iq in range(2):
                q.append(jnp.asarray(np.stack([pairs[t][iq]
                                               for t in range(6)])))
        omga = jnp.zeros(
            (6,) + tuple(field_shape("delp", n, ng, cfg.km)),
            dtype=self._storage_dtype)
        bundle = {"state": jstate, "press": press, "q": q, "omga": omga,
                  "nh": nh}
        # Correct-by-construction (GLM review): the primary IC provenance
        # ends AT the configured storage dtype, so the boundary guard in
        # step() never has to reject the model's own IC. For the certified
        # fp64 default this is an identity cast (every leaf is already
        # float64 -> astype is a no-op, byte-identical). For a future fp32
        # run it is the one place the IC is downcast; every OTHER
        # provenance (restart reads, external ICs) is caught by step()'s
        # boundary guard instead.
        bundle = jax.tree_util.tree_map(
            lambda a: (a.astype(self._storage_dtype)
                       if jnp.issubdtype(getattr(a, "dtype", np.int64),
                                         jnp.inexact) else a),
            bundle)
        return self.to_windows(bundle) if self.window_layout else bundle

    def nh_from_hydrostatic_bundle(self, bundle) -> dict:
        """A hydrostatic six-face bundle (e.g. ``era5_to_fv3_duo_bundle``)
        as this NH model's IC, by FV3's ``make_nh`` (``init_hydro.F90:
        147-158``) exactly as :meth:`dcmip16_initial_state` builds it:
        ``w`` is set to zero, ``delz`` comes from the bundle's own hydrostatic
        column with the VIRTUAL temperature ``pt * (1 + zvir*q)`` (the
        oracle builds delz before its moist pt division; ``pt`` here is
        temperature), then this lane's ``p_var_nonhydrostatic`` and NH
        carry.  The bundle must be built on this model's grid and ak/bk.
        """
        cfg = self.config
        if cfg.hydrostatic:
            raise ValueError("nh_from_hydrostatic_bundle needs a "
                             "hydrostatic=False model")
        if bundle.get("nh") is not None or "delz" in bundle["state"]:
            raise ValueError("nh_from_hydrostatic_bundle: the bundle is "
                             "already non-hydrostatic")
        n, ng = self.grid.n, self.grid.ng
        ci = slice(ng, ng + n)
        st = bundle["state"]
        ptw = np.asarray(st["pt"])[:, ci, ci]
        if self.zvir != 0.0:
            ptw = ptw * (1.0 + self.zvir * np.asarray(bundle["q"][0])[:, ci, ci])
        delz = jnp.asarray(make_nh_delz(np.asarray(st["delp"])[:, ci, ci],
                                        ptw, self._ak[0]))
        press = p_var_nonhydrostatic(
            st["delp"], delz, st["pt"], ptop=self._ptop, akap=FV3_KAPPA,
            n=n, ng=ng, km=cfg.km)
        flat_ctx = (self._flat_ctx_jax if self.window_layout is not None
                    else self._ctx_jax)
        out = {**bundle, "press": press,
               "state": {**st, "w": jnp.zeros_like(st["pt"]), "delz": delz},
               "nh": build_nh_carry(flat_ctx, cfg.km, flat_ctx.hs6)}
        return self.to_windows(out) if self.window_layout else out

    @property
    def sixface_halo_tables(self):
        """The six-face ``DuoHaloTables`` this model's exchanges are built
        on (the flat context's tables under a window layout).  Public so
        the driver's face-stacked physics step can reuse the certified
        exchange tables instead of reaching into private context."""
        ctx = (self._flat_ctx_jax if self.window_layout is not None
               else self._ctx_jax)
        return ctx.tab

    # ------------------------------------------------------------------
    # window layout conversions (M6)
    # ------------------------------------------------------------------

    def to_windows(self, bundle):
        """Six-face bundle -> window-stacked bundle (every horizontal array
        gathered into its 6*kt*kt windows, placed on the window sharding
        when the step is SPMD).  Identity when the model runs on faces."""
        if self.window_layout is None:
            return bundle
        if self.window_layout.kt == 1 and self._window_sharding is None:
            return bundle                      # W == m_a: the flat layout
        from legoesm.grids.fv3_duo_windows import (gather_windows,
                                                   horizontal_axes)
        lay, sh = self.window_layout, self._window_sharding

        def conv(a):
            if (hasattr(a, "ndim")
                    and horizontal_axes(lay, a.shape, 6) is not None):
                # host-side gather: on device every one of the nb window
                # slices is its own eagerly compiled XLA program per leaf
                # (nb*leaves executables cached per process -- ~1.9 GB at
                # C96 kt=3, growing with kt^2; 216-rank C192 OOM 2026-09-05)
                w = gather_windows(lay, np.asarray(a), np)
                if sh is None:
                    return jnp.asarray(w)
                # NOT device_put: for a multi-process sharding device_put
                # first asserts the host array is identical on every process
                # by gathering the WHOLE array across all ranks, per leaf
                # (jax dispatch._device_put_sharding_impl) -- 27 GB/rank and
                # 5 h for the 216-rank C192 IC (job 9654155).  The callback
                # form transfers only this process's shards.
                return jax.make_array_from_callback(
                    w.shape, sh, lambda idx, w=w: w[idx])
            return a
        return jax.tree_util.tree_map(conv, bundle)

    def to_flat(self, bundle):
        """Window-stacked bundle -> six-face bundle: each window's OWNED
        cells (host-side scatter, no device collective).  Identity when
        the model runs on faces."""
        if self.window_layout is None:
            return bundle
        if self.window_layout.kt == 1:
            return jax.tree_util.tree_map(
                lambda a: np.asarray(a) if hasattr(a, "ndim") else a, bundle)
        from legoesm.grids.fv3_duo_windows import (scatter_owned,
                                                   horizontal_axes)
        lay = self.window_layout

        def conv(a):
            if (hasattr(a, "ndim")
                    and horizontal_axes(lay, a.shape, lay.nb) is not None):
                return scatter_owned(lay, np.asarray(a), np)
            return a
        return jax.tree_util.tree_map(conv, bundle)
