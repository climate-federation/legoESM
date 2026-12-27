"""Turbulence output container.

TurbulenceOutput is the common interface between all turbulence backends.
All schemes produce the same NamedTuple so that downstream integration
code can be backend-agnostic.
"""

from __future__ import annotations

from typing import NamedTuple

import jax


class TurbulenceOutput(NamedTuple):
    """Output from a turbulence scheme (backend-agnostic).

    Tendency fields have shape (ncol, nlev).
    Diffusivity fields have shape (ncol, nlev).
    Surface fields have shape (ncol,).

    Fields
    ------
    du_dt : jax.Array
        Zonal wind tendency [m/s^2], shape (ncol, nlev).
    dv_dt : jax.Array
        Meridional wind tendency [m/s^2], shape (ncol, nlev).
    dT_dt : jax.Array
        Temperature tendency [K/s], shape (ncol, nlev).
    dq_v_dt : jax.Array
        Water vapor mixing ratio tendency [kg/kg/s], shape (ncol, nlev).
    Km : jax.Array
        Eddy diffusivity for momentum [m^2/s], shape (ncol, nlev).
    Kh : jax.Array
        Eddy diffusivity for heat [m^2/s], shape (ncol, nlev).
    shflx : jax.Array
        Surface sensible heat flux [W/m^2], shape (ncol,).
    lhflx : jax.Array
        Surface latent heat flux [W/m^2], shape (ncol,).
    ustar : jax.Array
        Friction velocity [m/s], shape (ncol,).
    h_pbl : jax.Array
        Diagnosed PBL height [m], shape (ncol,).
    cloud_fraction : jax.Array or None
        Optional sub-grid LIQUID cloud fraction [-] diagnosed from the scheme's
        own PDF (CLUBB ADG1 double-Gaussian; clubb_lite single-Gaussian
        ``0.5 erfc(-s/(sqrt2 sigma_s))``), shape (ncol, nlev).  ``None`` (the
        default) for schemes that carry no PDF cloud closure (louis, tke, ...),
        in which case radiation keeps using the grid-scale cloud scheme
        (sundqvist / xu_randall).  A moist higher-order closure's cloud fraction
        is physically less overcast than the RH-diagnosed one over a saturated
        marine BL; ``cloud_scheme="clubb"`` routes THIS field to RRTMGP.
    dq_c_dt : jax.Array or None
        Optional CLOUD LIQUID mixing-ratio tendency [kg/kg/s], shape
        ``(ncol, nlev)``.  ``None`` (the default) for every scheme that does not
        exchange condensate with the host, which is all of them unless CLUBB's
        ``liquid_partition`` is on.  When present it REPLACES the host's cloud
        liquid with the closure's own (``(rcm − q_c)/dt``, CAM
        ``clubb_intr.F90:2160``) and is paired with a ``dq_v_dt`` that has had
        that same liquid removed, so the two together conserve total water.
        Dropping it while keeping ``dq_v_dt`` would therefore DESTROY water; a
        lane that cannot route it must refuse the configuration rather than
        ignore the field.
    wtheta_flux : jax.Array or None
        Optional DIAGNOSTIC kinematic heat flux ``⟨w'θ'⟩`` [K m/s] the scheme would
        transport at the given mean state, shape (ncol, nlev), on FULL levels. For a
        local K-closure this is ``−Kh·∂θ/∂z`` (down-gradient); for a nonlocal closure
        it INCLUDES the counter-gradient term (``−Kh·(∂θ/∂z − γ)``). ``None`` (the
        default) for schemes that do not expose it. It is a pure diagnostic — it does
        NOT feed the tendencies (those come from the flux DIVERGENCE / implicit solve)
        and so cannot change any run. Consumed only by the LES-suite Q1 diagnostic
        score (``les_suite`` compares it to the LES flux at the LES mean state).
    relvar : jax.Array or None
        Optional CAM6 relative cloud-water variance ``rcm**2/qclvar`` [-] for
        MG2 (``clubb_intr.F90:2416-2425``), shape (ncol, nlev).  Produced only
        by prognostic CLUBB with the liquid partition; ``None`` otherwise.
    Kh_iface : jax.Array or None
        Heat eddy diffusivity [m^2/s] on ALL ``nlev+1`` interfaces, top-first,
        shape (ncol, nlev+1): the interface values the scheme itself used in its
        vertical-diffusion solve, with zero at the model-top and surface
        interfaces (CAM6's ``kvh`` convention for non-CLUBB schemes).  Prognostic
        CLUBB exports its ``Kh_zm`` of the final sub-step on every interface,
        surface included (CAM6 clubb_intr ``khzm``); CAM's zeroing above
        ``top_lev`` is left to the consumer.  ``None`` for schemes that compute
        their diffusivity on full levels only (tke, edmf, clubb_lite) and for
        diagnostic CLUBB.  Not read by any tendency; it is the input CAM6 droplet
        activation needs.
    wp2_iface : jax.Array or None
        Vertical-velocity variance ``w'^2`` [m^2/s^2] on the ``nlev+1``
        interfaces, top-first, shape (ncol, nlev+1): prognostic CLUBB's moments at
        the end of the final sub-step (what CAM6 leaves in ``WP2_nadv`` for
        ``microp_aero``).  ``None`` for every other scheme.  Not read by any
        tendency.
    """
    du_dt: jax.Array
    dv_dt: jax.Array
    dT_dt: jax.Array
    dq_v_dt: jax.Array
    Km: jax.Array
    Kh: jax.Array
    shflx: jax.Array
    lhflx: jax.Array
    ustar: jax.Array
    h_pbl: jax.Array
    cloud_fraction: jax.Array | None = None
    wtheta_flux: jax.Array | None = None
    dq_c_dt: jax.Array | None = None
    # Surface water flux the kernel actually used as its moisture BC [kg/m2/s,
    # positive up]: the prescribed tile water or lhflx / L_v(T_sfc).  The water
    # ledgers and CMOR evspsbl read THIS, never lhflx / L_v.
    evap_sfc: jax.Array | None = None
    relvar: jax.Array | None = None
    Kh_iface: jax.Array | None = None
    wp2_iface: jax.Array | None = None
    # CLOUD ICE tendency [kg/kg/s], (ncol, nlev): WRF MYNN-EDMF's ``dqi``
    # (turbulence=mynn25 on a lane with an ice tracer).  None otherwise; a lane
    # that cannot route a non-None value must refuse (it would destroy ice).
    # Appended LAST (positional ABI).
    dq_i_dt: jax.Array | None = None
    # CAM7 CLUBB-MF plume cloud fraction [-] and in-cloud condensate [kg/kg],
    # (ncol, nlev) top-down, sub-cycle mean (prognostic CLUBB with clubb_mf
    # only; None otherwise).  Appended LAST.
    mf_cloudfrac: jax.Array | None = None
    mf_qc: jax.Array | None = None
    # ICON turbdiff saturation-deficit standard deviation [kg/kg] on half
    # levels, consumed by KOE cloud cover during the same physics call.
    sdss: jax.Array | None = None
    # Tendencies {tracer name: (ncol, nlev)} [kg/kg/s, 1/kg/s] of cloud ice,
    # rain, snow and their numbers from prognostic CLUBB with
    # hydrometeor_mixing (column mass unchanged).  A lane that hands CLUBB its
    # hydrometeors must apply them.
    dq_hydrometeors_dt: dict[str, jax.Array] | None = None
