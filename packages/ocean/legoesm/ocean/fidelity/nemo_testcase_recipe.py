"""Pure-config legoESM cards for the certified NEMO 5.0.2 test cases.

The domain formulas are transcribed from NEMO's ``tests/LOCK_EXCHANGE`` and
``tests/OVERFLOW`` user definitions.  Dynamics are selected exclusively from
the shared lat-lon C-grid model; this module contains no solver or oracle I/O.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from legoesm.core.field import Field
from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
from legoesm.grids.tripole import create_tripole_grid
from legoesm.core.ocean_constants import NEMO_CONSTANTS_CONFIG
from legoesm.ocean.dynamics.barotropic_common import nemo_auto_substeps
from legoesm.ocean.eos import NemoSEOSConfig
from legoesm.ocean.fidelity.nemo_recipe import (
    NEMOModelRecipeConfig,
    NEMORecipe,
    nemo_gyre_emp,
    nemo_gyre_qsr,
    nemo_gyre_t_star,
    nemo_gyre_wind,
    nemo_gyre_zero_mean_emp,
    nemo_lat_lon_model_config,
)
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.convection.config import (
    EnhancedDiffusionConfig,
    OceanConvectionConfig,
)
from legoesm.ocean.physics.shortwave_penetration import ShortwavePenetrationConfig
from legoesm.ocean.fidelity.reference_config import reference_ocean_config
from legoesm.ocean.state import ENSVorticityConfig, LatLonCGridOceanConfig
from legoesm.ocean.sponge import SpongeForcing
from legoesm.ocean.vertical import (
    NemoEENBarotropicOperands,
    nemo_fe3mask_from_tmask,
    create_full_step_coordinate,
    create_partial_cell_coordinate,
    create_z_star_from_thicknesses,
)

from legoesm import constants


class NEMOTestcaseCard(NamedTuple):
    """A runnable recipe plus source-pinned test-case metadata."""

    case: str
    recipe: NEMORecipe
    dt_s: float
    n_steps: int
    dummy_bottom_records: int
    bbl_adv_option: int
    bbl_diffusive_option: int
    bbl_aht_m2_s: float
    bbl_gamma_s: float
    surface_boundary_condition: str = "none"
    surface_input_operator: str = "none"
    transcendentals: str = "libm"
    precision_policy: str = "fp64"
    # Selected oracle mechanisms that are not yet in the shared execution
    # program.  This is deliberately card data: callers and gates can refuse a
    # partial card rather than silently substituting another scheme.
    unmeasured_features: tuple[str, ...] = ()
    # Coupled-deck option, deliberately tri-state for legacy cards.  ORCA2
    # must spell this out so no caller can inherit an implicit iceberg choice.
    icebergs_enabled: bool | None = None
    iceberg_inputs: tuple[str, ...] | None = None
    # NEMO ln_Jperio; False is walled N/S.  Model config scopes each step's
    # neighbour statements to this card value (lbclnk.f90:2028-2034).
    j_periodic: bool = False
    # Exact resolved input for parameterised cards (SWG, GYRE).  Legacy cards
    # leave this unset until their own deck audit is promoted; SWG and GYRE
    # require it at their public validation boundary.
    resolved_namelist: object | None = None


class GYRERouting(NamedTuple):
    """The four explicit routing choices on a resolved GYRE card."""

    tke_shear_step_entry_ssh: bool
    qsr_kbb_live_stretch: bool
    qsr_kmm_source_association: bool
    vmix_eos_use_config_rho0: bool


GYRE_MAIN_ROUTING = GYRERouting(True, True, True, True)
GYRE_LANE_CERTIFIED_ROUTING = GYRERouting(False, False, False, False)
# DECISION 191 (user, 2026-10-31): the shipped GYRE card keeps main's routing.
GYRE_CARD_ROUTING = GYRE_MAIN_ROUTING


class GyreResolvedNamelist(NamedTuple):
    """Resolved GYRE choices consumed by the certified card.

    The run-control fields are retained even where they do not enter one model
    step, so an acquisition, a short ladder, and a long driver can all print
    the deck they actually selected.  The remaining fields are the physical
    and scheme pins already embodied by ``gyre_vector_ene_c2``; validation
    rejects any unsupported hybrid instead of accepting an inert-looking
    namelist change.
    """

    cn_exp: str = "GYRE_OMIP_L2"
    nn_it000: int = 1
    nn_itend: int = 4320
    nn_date0: int = 10101
    nn_leapy: int = 30
    nn_stock: int = 4320
    nn_write: int = 60
    nn_istate: int = 0
    nn_GYRE: int = 1  # noqa: N815 - exact NEMO namelist spelling
    ln_bench: bool = False
    jpkglo: int = 31
    rn_Dt_s: float = 14400.0  # noqa: N815 - exact NEMO namelist spelling
    ln_meshmask: bool = False
    l_runstat: bool = False
    ptimincr: int = 1
    nn_fsbc: int = 1
    ln_usr_sbc: bool = True
    ln_traqsr: bool = True
    ln_qsr_2bd: bool = True
    nn_chldta: int = 0
    rn_shlat: float = 0.0
    ln_non_lin: bool = True
    ln_teos10: bool = True
    ln_eos80: bool = False
    ln_seos: bool = False
    ln_traadv_fct: bool = True
    nn_fct_h: int = 2
    nn_fct_v: int = 2
    ln_traldf_lap: bool = True
    ln_traldf_iso: bool = True
    nn_aht_ijk_t: int = 0
    rn_Ud_m_s: float = 0.02  # noqa: N815 - exact NEMO namelist spelling
    rn_Ld_m: float = 100000.0  # noqa: N815 - exact NEMO namelist spelling
    ln_dynadv_vec: bool = True
    nn_dynkeg: int = 0
    ln_dynvor_ene: bool = True
    ln_hpg_sco: bool = True
    ln_dynspg_ts: bool = True
    nn_bt_flt: int = 3
    rn_bt_alpha: float = 0.07
    ln_bt_auto: bool = True
    rn_bt_cmax: float = 0.8
    ln_dynldf_lap: bool = True
    ln_dynldf_blp: bool = False
    ln_dynldf_lev: bool = True
    nn_ahm_ijk_t: int = 0
    rn_Uv_m_s: float | None = 2.0  # noqa: N815 - NEMO spelling
    rn_Lv_m: float | None = 100000.0  # noqa: N815 - NEMO spelling
    rn_csmc: float = 3.5
    rn_minfac: float = 1.0
    rn_maxfac: float = 1.0
    ln_zdftke: bool = True
    ln_zdfevd: bool = True
    nn_evdm: int = 1
    rn_evd_m2_s: float = 100.0
    rn_avm0_m2_s: float = 1.2e-4
    rn_avt0_m2_s: float = 1.2e-5
    nn_avb: int = 0
    nn_havtb: int = 0
    nn_etau: int = 0
    key_qco: bool = True
    key_vco_1d: bool = True
    key_RK3: bool = True  # noqa: N815 - exact NEMO preprocessor spelling


GYRE_SHIPPED_NAMELIST = GyreResolvedNamelist()
GYRE_R4_NAMELIST = GYRE_SHIPPED_NAMELIST._replace(
    nn_GYRE=4,
    rn_Dt_s=3600.0,
    rn_Ld_m=25000.0,
    rn_Lv_m=25000.0,
    nn_itend=26280,
    nn_stock=8760,
    nn_write=24,
    l_runstat=True,
)
GYRE_R4_SMAG_NAMELIST = GYRE_R4_NAMELIST._replace(
    ln_dynldf_lap=False,
    ln_dynldf_blp=True,
    nn_ahm_ijk_t=32,
    rn_Uv_m_s=None,
    rn_Lv_m=None,
)


_GYRE_RUNTIME_FIELDS = frozenset({
    "nn_GYRE", "rn_Dt_s", "rn_Ld_m", "nn_itend",
    "nn_stock", "nn_write", "ln_meshmask", "l_runstat", "ptimincr",
})
_GYRE_MOMENTUM_LDF_FIELDS = frozenset({
    "ln_dynldf_lap", "ln_dynldf_blp", "ln_dynldf_lev", "nn_ahm_ijk_t",
    "rn_Uv_m_s", "rn_Lv_m", "rn_csmc", "rn_minfac", "rn_maxfac",
})


def validate_gyre_namelist(namelist: GyreResolvedNamelist) -> None:
    """Reject unsupported GYRE physics or malformed runtime controls."""

    if not isinstance(namelist, GyreResolvedNamelist):
        raise TypeError("GYRE namelist must be a GyreResolvedNamelist")
    fixed = GYRE_SHIPPED_NAMELIST._asdict()
    for name, value in namelist._asdict().items():
        if (name not in _GYRE_RUNTIME_FIELDS
                and name not in _GYRE_MOMENTUM_LDF_FIELDS
                and value != fixed[name]):
            raise ValueError(
                f"unsupported GYRE namelist value {name}={value!r}; "
                f"certified value is {fixed[name]!r}"
            )
    if (not isinstance(namelist.nn_GYRE, int)
            or isinstance(namelist.nn_GYRE, bool) or namelist.nn_GYRE < 1):
        raise ValueError("GYRE nn_GYRE must be a positive integer")
    if namelist.rn_Dt_s <= 0.0:
        raise ValueError("GYRE rn_Dt must be positive")
    if namelist.rn_Ld_m <= 0.0:
        raise ValueError("GYRE rn_Ld must be positive")
    lap = (
        namelist.ln_dynldf_lap,
        namelist.ln_dynldf_blp,
        namelist.ln_dynldf_lev,
        namelist.nn_ahm_ijk_t,
    ) == (True, False, True, 0)
    smag_blp = (
        namelist.ln_dynldf_lap,
        namelist.ln_dynldf_blp,
        namelist.ln_dynldf_lev,
        namelist.nn_ahm_ijk_t,
    ) == (False, True, True, 32)
    if not (lap or smag_blp):
        raise ValueError(
            "unsupported GYRE momentum lateral diffusion: implemented decks "
            "are level Laplacian mode 0 and level Smagorinsky bilaplacian "
            "mode 32")
    if lap:
        if namelist.rn_Uv_m_s is None or namelist.rn_Uv_m_s <= 0.0:
            raise ValueError("GYRE Laplacian mode 0 requires positive rn_Uv")
        if namelist.rn_Lv_m is None or namelist.rn_Lv_m <= 0.0:
            raise ValueError("GYRE Laplacian mode 0 requires positive rn_Lv")
    else:
        if namelist.rn_Uv_m_s is not None or namelist.rn_Lv_m is not None:
            raise ValueError(
                "GYRE Smagorinsky mode 32 requires rn_Uv/rn_Lv absent")
    # Pinned in both modes: Laplacian mode 0 never reads them, so a changed
    # value there would be an inert namelist edit.
    if (namelist.rn_csmc, namelist.rn_minfac, namelist.rn_maxfac) != (
            3.5, 1.0, 1.0):
        raise ValueError(
            "GYRE Smagorinsky fields: the card implements exactly "
            "rn_csmc=3.5 and rn_minfac=rn_maxfac=1.0 (mode 32; Laplacian "
            "mode 0 does not read them)")
    for _name in ("nn_it000", "nn_itend", "nn_stock", "nn_write", "ptimincr"):
        _value = getattr(namelist, _name)
        if not isinstance(_value, int) or isinstance(_value, bool):
            raise ValueError(f"GYRE {_name} must be an integer, got {_value!r}")
    if namelist.nn_it000 != 1 or namelist.nn_itend < namelist.nn_it000:
        raise ValueError("GYRE card supports nn_it000=1 and nn_itend >= 1")
    if namelist.nn_stock < 1 or namelist.nn_write < 1:
        raise ValueError("GYRE nn_stock/nn_write must be positive")
    if namelist.ptimincr < 1:
        raise ValueError("GYRE ptimincr must be positive")


class GYRESurfaceBoundaryCondition(NamedTuple):
    """Analytic fields emitted by GYRE ``usrdef_sbc`` on T points."""

    qsr_w_m2: jnp.ndarray
    t_star_c: jnp.ndarray
    emp_kg_m2_s: jnp.ndarray
    utau_pa: jnp.ndarray
    vtau_pa: jnp.ndarray
    taum_pa: jnp.ndarray
    wndm_m_s: jnp.ndarray


def _model_config(
    *, barotropic_time_filter: str, n_barotropic_substeps: int,
    nemo_barotropic_filter_alpha: float,
    bbl_adv_option: int, bbl_gamma_s: float,
    bbl_diffusive_option: int, bbl_aht_m2_s: float,
    whole_step_identity: str,
    tke_langmuir_evaluation: str | None,
) -> LatLonCGridOceanConfig:
    """The selectors shared by both certified ``key_qco + key_RK3`` runs."""

    if whole_step_identity not in {
        "lane1_flux_up3", "gyre_vector_ene_c2", "orca2_vector_een_c2",
        "vortex_flux_up3_een", "vortex_vector_een_c2",
    }:
        raise ValueError(
            "unknown whole_step_identity; expected 'lane1_flux_up3' or "
            "'gyre_vector_ene_c2' or 'orca2_vector_een_c2' or "
            "'vortex_flux_up3_een' or 'vortex_vector_een_c2'"
        )

    if whole_step_identity == "vortex_vector_een_c2":
        # DECISION 73 (operator note BJ).  The second VORTEX card is the first
        # one with ONE thing changed: namelist_cfg:182,185 select vector-
        # invariant momentum instead of the flux-form third-order upstream
        # scheme, and NEMO's own resolved run says what that means --
        # "vector form : keg + zad + vor is used" and "total vorticity =
        # Coriolis + relative vorticity" (round-3 ocean.output:723,739).
        #
        # So three things move together, and all three are NEMO's, read from
        # the compiled dispatch rather than chosen here:
        #   * dynadv.f90:135-138 replaces the flux-form momentum advection
        #     with the kinetic-energy gradient plus the vertical advection of
        #     momentum;
        #   * dynvor.f90:861-864 hands the SAME energy-and-enstrophy triad the
        #     relative vorticity as well as the planetary one, where the flux
        #     card's arm gets the planetary one plus a metric term;
        #   * namelist_cfg:183 nn_dynkeg = 0 selects the mean-of-squares
        #     kinetic-energy gradient, not the Hollingsworth correction.
        # Nothing else about the card moves: it is built from the flux card's
        # own configuration and only these fields are replaced, so "one
        # variable" is structural here and not a claim in prose.
        base = _model_config(
            barotropic_time_filter=barotropic_time_filter,
            n_barotropic_substeps=n_barotropic_substeps,
            nemo_barotropic_filter_alpha=nemo_barotropic_filter_alpha,
            bbl_adv_option=bbl_adv_option,
            bbl_gamma_s=bbl_gamma_s,
            bbl_diffusive_option=bbl_diffusive_option,
            bbl_aht_m2_s=bbl_aht_m2_s,
            whole_step_identity="vortex_flux_up3_een",
            tke_langmuir_evaluation=tke_langmuir_evaluation,
        )
        return base._replace(
            momentum_advection="vector_invariant",
            # dyn_adv no longer carries the momentum flux, so the flux-form
            # scheme selector must not be left behind pointing at the routine
            # the other card runs.  The field has no "unused" value, so this
            # card carries the SAME inert value GYRE's and ORCA2's
            # vector-invariant cards carry (the library default), which is the
            # existing convention for a selector NEMO never reaches on a
            # vector-form deck.
            momentum_flux_scheme="upwind",
            # dynadv.f90:138 CALL dyn_zad: the vertical advection of momentum
            # is the advective form, not the flux-form UP3 vertical flux the
            # other card runs.
            vertical_momentum_scheme="nemo_advective",
            # stp2d.f90:153 CALL wzv(..., np_velocity): the vertical velocity
            # dyn_zad consumes is NEMO's own wzv result -- the bottom-up
            # integral of the live-thickness horizontal divergence plus
            # NEMO's scale-factor term (sshwzv.f90:295-298) -- NOT legoESM's
            # generic z-star diagnosis, which redistributes the column's own
            # surface tendency through the column and forces the vertical
            # velocity to zero at the surface.  Measured on this card's own
            # kt=1 boundary (round-5 receipt): the generic form is the WHOLE
            # of the vector card's first-stage momentum error.  GYRE, DINO
            # and ORCA2 already select this arm; VORTEX inherited the
            # generic default from the flux card, which never calls dyn_zad.
            zad_qco_evaluation="nemo_literal",
            # stprk3.f90:225 -> stp2d.f90:149 -> stp2d.f90:153: NEMO's RK3
            # program leaves the PREVIOUS step's linear extrapolation in the
            # after slot, and that is what the first wzv call's scale-factor
            # term is built from.  STATED here, never inferred from the time
            # integrator or any other field (decision 75).
            nemo_first_wzv_after_ssh="rk3_extrapolated_carried",
            # DECISION 85 (operator note BT), measured in rounds 194/198
            # and landed here.  In NEMO's vector-invariant RK3 stage the
            # continuity solve is called TWICE and the two calls are not the
            # same statement: stprk3_stg.f90:289-300 hands wzv the RAW stage
            # velocity for the momentum program, while the tracer program
            # re-solves it on the transports (traadv.f90:268); sshwzv.f90:
            # 271-299 is the solve itself.  Both fields are STATED here, per
            # decision 75 -- the split is NOT inferred from the time
            # integrator, the momentum form or wzv_call2_evaluation.
            wzv_call2_evaluation="nemo_literal",
            nemo_stage_momentum_wzv_split=True,
            # nn_dynkeg = 0 (namelist_cfg:183); dynkeg.f90 takes its
            # mean-of-squares arm, not the Hollingsworth correction.
            ke_gradient_scheme="c2",
            # dynvor.f90:861-864, n_dynadv = np_VEC_c2: ntot = np_CRV, so the
            # triad is handed the relative vorticity PLUS the planetary one.
            # This is the arm the ORCA2 card already selects; nothing new is
            # written for it here.
            vorticity_scheme="een_total",
        )

    if whole_step_identity == "vortex_flux_up3_een":
        # VORTEX runs the SAME flux-form UP3 / FCT2 / hpg_sco / zdfcst RK3
        # program as the two tanks (namelist_cfg:143-152,182-185,198,252-260),
        # so build that identity and change only what its own namelist selects
        # differently.
        #
        # WHAT IS *NOT* CHANGED HERE, AND WHY THE CARD FAILS ITS EXECUTION
        # GATE.  namelist_cfg:193 selects ln_dynvor_een with a LIVE beta-plane
        # f, and dynvor.F90:874 routes that to np_EEN.  Under
        # ln_dynadv_vec=.false. (namelist_cfg:182) NEMO's dyn_vor takes its
        # FLUX-FORM arm, which calls vor_een on the PLANETARY vorticity alone
        # -- so on this case EEN *is* the Coriolis discretisation, a triad-
        # weighted f x u.  legoESM binds its own EEN arm to VECTOR-INVARIANT
        # momentum (ocean_model_latlon_cgrid.py:4454-4462 refuses the pair
        # outright, because its flux-form branch never receives f_vtx) and
        # gives the flux-form branch the 4-point C-grid average instead.
        # Selecting een_total here would not build; selecting nothing and
        # running the 4-point average would silently substitute a different
        # Coriolis operator for NEMO's.  The card therefore leaves the
        # inherited selectors alone and DECLARES the gap in
        # unmeasured_features, which makes
        # validate_nemo_testcase_card_for_execution refuse it.
        base = _model_config(
            barotropic_time_filter=barotropic_time_filter,
            n_barotropic_substeps=n_barotropic_substeps,
            nemo_barotropic_filter_alpha=nemo_barotropic_filter_alpha,
            bbl_adv_option=bbl_adv_option,
            bbl_gamma_s=bbl_gamma_s,
            bbl_diffusive_option=bbl_diffusive_option,
            bbl_aht_m2_s=bbl_aht_m2_s,
            whole_step_identity="lane1_flux_up3",
            tke_langmuir_evaluation=tke_langmuir_evaluation,
        )
        return base._replace(
            # namelist_cfg's namzdf block does NOT set ln_zad_Aimp, so
            # namelist_ref:1177 leaves it .false. and NEMO never compiles the
            # Courant-dependent implicit vertical advection.  The tanks share
            # this identity and their campaign decks resolve it .true., which
            # is why the inherited value is True; VORTEX must state its own.
            # This is executed physics (ocean_model_latlon_cgrid.py takes a
            # different arm), not metadata, so it is explicit here.
            adaptive_implicit_vertadv=False,
            # namelist_cfg:130 selects ln_seos, not the campaign's TEOS-10
            # (decision 69, operator note BG).  eosbn2.F90:300-302 is the
            # density statement; the coefficients are namelist_cfg:132-138 and
            # the unset references are eosbn2.F90:89-90.  Both are stated here
            # because a defaulted coefficient is a hidden choice: the shared
            # NemoSEOSConfig defaults are DINO's, not this case's.
            eos="nemo_seos",
            eos_nemo_seos=_VORTEX_SEOS,
            # This card's S-EOS is depth-blind (rn_mu1 = rn_mu2 = 0), so the
            # geometric-depth EOS argument the TEOS-10 cards need buys nothing
            # here and its ladder machinery would be dead weight.
            eos_depth="insitu",
            # namelist_cfg:193 ln_dynvor_een with namelist_cfg:182
            # ln_dynadv_vec=.false.: dynvor.F90:874 routes np_EEN and
            # dyn_vor_init (dynvor.F90:891-893) hands the flux-form arm
            # ntot = np_CME, whose metric term is bitwise zero on this
            # Cartesian mesh (usrdef_hgr.F90:160-163).  So the energy-and-
            # enstrophy triad IS this case's Coriolis operator, and the card
            # selects it rather than legoESM's 4-point C-grid average.
            vorticity_scheme="een_planetary",
            # The triad already carries f, so the Matsuno rotation must be off
            # or f would enter twice (dyn_vor is called once per stage).
            coriolis_scheme="explicit_ab2",
            # domzgr_substitute.h90:130 e3f_vor = e3f_0vor*(1+r3f), built by
            # dynvor.F90:918-950 and domqco.F90:233-246.
            een_e3f_scheme="nemo_avg4",
            # dynvor.F90:791-792,804-806 weight the transport by the neighbour
            # face width and normalise by the local one.
            een_metric_weighting="nemo",
            # vor_een never fills or masks zwz (ln_dynvor_msk is irrelevant on
            # the np_COR/np_CME arms), so the vertex field stays live at the
            # coast; a Neumann fill would be a different operator.
            een_q_boundary="nemo_live",
            # dynspg_ts.F90:1326-1345 (dyn_cor_2D_init, np_EEN): the barotropic
            # substeps run the SAME triad on ff_f/e3f_vor, accumulated over the
            # column with the live e3u/e3v(Kmm).  The split must be "live" so
            # the depth-mean of the baroclinic Coriolis above is subtracted
            # with the SAME stencil the substeps add back; a frozen or 4-point
            # subtraction would leave a residual rotation.
            barotropic=base.barotropic._replace(
                barotropic_coriolis="een_metric",
                barotropic_een_seed="nemo_kmm",
                barotropic_een_coefficient_evaluation="nemo_literal",
            ),
            barotropic_coriolis_split="live",
        )

    if whole_step_identity == "orca2_vector_een_c2":
        # ORCA2 runs the same coupled WS-RK3/QCO stage program as GYRE, but
        # dynvor.F90:1326-1332 selects EEN (not ENE), eosbn2.F90 selects EOS-80,
        # and traqsr.F90 selects RGB light.  Build this by specializing the
        # shared GYRE identity; no stage formula lives in this card.
        base = _model_config(
            barotropic_time_filter=barotropic_time_filter,
            n_barotropic_substeps=n_barotropic_substeps,
            nemo_barotropic_filter_alpha=nemo_barotropic_filter_alpha,
            bbl_adv_option=bbl_adv_option,
            bbl_gamma_s=bbl_gamma_s,
            bbl_diffusive_option=bbl_diffusive_option,
            bbl_aht_m2_s=bbl_aht_m2_s,
            whole_step_identity="gyre_vector_ene_c2",
            tke_langmuir_evaluation=tke_langmuir_evaluation,
        )
        # ORCA2 namelist_cfg:389 selects TKE, so zdfphy.F90:220-223 sets
        # l_zdfsh2=.TRUE. and :264-286 calls zdf_sh2 before zdf_tke.  Under
        # key_RK3, stprk3.F90:164-165 passes Kbb=Nbb and Kmm=Nbb: the executed
        # zdfsh2.F90:78-100 arm is face-native Nbb*Nbb (whole-step entry), with
        # avm summed on the faces and the same live-QCO face metric in both
        # divisor factors.  Never call Nbb "now" (time-level Rule 1d).
        tke = base.physics.vertical_mixing.tke._replace(
            n2_eos_form="eos80",
            tke_shear_production="nemo_face_native_nbb2",
            tke_shear_avm_weighting="nemo_face",
            tke_shear_metric_source="nemo_qco_live_face",
            # namelist_ref:1255-1259; zdftke.F90:255.  Mode 1 is the shared
            # source-literal tanh(10*fr_i) arm, not raw fr_i (mode 2).
            eice=1,
        )
        convection = base.physics.convection._replace(
            enhanced_diffusion=base.physics.convection.enhanced_diffusion._replace(
                n2_eos_form="eos80",
                # ORCA2 namelist_cfg:391 nn_evdm = 0 (GYRE's deck sets 1):
                # zdf_evd touches avm only under IF( nn_evdm == 1 )
                # (zdfevd.f90:121-135), so EVD mixes tracers, never momentum.
                nu_conv=0.0,
            )
        )
        physics = base.physics._replace(
            vertical_mixing=base.physics.vertical_mixing._replace(tke=tke),
            convection=convection,
            shortwave_penetration=ShortwavePenetrationConfig(
                scheme="nemo_qsr_rgb", nemo_time_step_s=10800.0
            ),
        )
        return base._replace(
            eos="nemo_eos80",
            physics=physics,
            # Round 77 (Decision 76): STATED on this card, never inherited
            # from the shared GYRE identity above and never inferred from the
            # time integrator.  ORCA2's OWN build runs the RK3 vector-invariant
            # program -- stp2d.f90:145-147 takes the "Vector Inv. Form"
            # Coriolis arm and :149 the "only KEG + ZAD in Vector Inv. Form"
            # advection -- and that program leaves the PREVIOUS step's linear
            # extrapolation ``ssh(:,:,Naa) = 2*ssh(:,:,Nbb) - ssh(:,:,Naa)``
            # in the after slot (stprk3.f90:239-241).  stp2d.f90:152 turns
            # that slot into ``r3t(:,:,Kaa) = ssh(:,:,Kaa) * r1_ht_0``
            # immediately before ``CALL wzv( ..., np_velocity )`` at
            # stp2d.f90:156, so the first wzv call's scale-factor term is
            # built from the extrapolation, not from a continuity prediction.
            nemo_first_wzv_after_ssh="rk3_extrapolated",
            # Round 23 (Decision 58): ORCA2-zps resolves the SAME
            # rk3_ws+vector_invariant+nemo_literal program GYRE-zco does and
            # now takes NEMO's separately evaluated momentum continuity solve
            # under its own explicit card choice.  This is not inferred from
            # EOS or any other selector; the fail-closed field remains stated
            # on each card that resolves the program.
            nemo_stage_momentum_wzv_split=True,
            vorticity_scheme="een_total",
            # ORCA2 resolves nn_ahm_ijk_t = -30 (run ocean.output:1184), so the
            # lateral momentum viscosity coefficient is READ whole from
            # eddy_viscosity_3D.nc rather than built from the grid metrics
            # (ldfdyn.f90:348-353).  GYRE resolves the metric formula and keeps
            # the shared default.
            lateral_viscosity_coefficient_source="nemo_ahm_3d_file",
            # nn_e3f_typ=0 and ln_dynvor_msk=F, identical source meanings to
            # the already-shared literal EEN operands used by GYRE's ENE arm.
            een_e3f_scheme="nemo_avg4",
            een_metric_weighting="nemo",
            een_q_boundary="nemo_live",
            barotropic=base.barotropic._replace(
                barotropic_coriolis="een_metric",
            ),
        )

    if whole_step_identity == "gyre_vector_ene_c2":
        # One collapsed resolved-GYRE identity.  The numerical blocks come from
        # the canonical NEMO/DINO card; only this testcase's OMIP TEOS-10/SCO,
        # RK3, and resolved GYRE parameter selections are supplied here.
        config = nemo_lat_lon_model_config(
            NEMOModelRecipeConfig(
                momentum_core="vector_invariant_ene",
                eos="nemo_teos10",
                tracer_advection="fct2",
                pgf_scheme="nemo_sco",
                pgf_quadrature="nemo_trapezoid",
                barotropic_solver="explicit_substep",
                n_barotropic_substeps=n_barotropic_substeps,
                barotropic_time_filter=barotropic_time_filter,
                momentum_time_integrator="rk3_ws",
                adaptive_implicit_vertadv=False,
                implicit_vertical_mixing=True,
                A_h=1.0e5,
                A_h_lat_scaling=False,
                A_h_floor=0.0,
                C_smag_lap=0.0,
                B_h=0.0,
                K_h=0.0,
                K_bih=0.0,
                gm_redi=True,
                kappa_GM=0.0,
                kappa_Redi=1000.0,
                redi_S_max=0.01,
                lateral_operator="nemo_iso_lap",
                mle=False,
                rgb_shortwave=False,
                normalize_freshwater=False,
                freeze_floor=False,
                bottom_drag_scheme="nemo_quadratic",
            )
        )
        tke = config.physics.vertical_mixing.tke._replace(
            # OMIP-style TEOS-10 deviation: both zdftke and zdfevd consume
            # eosbn2, not the S-EOS identity used by shipped GYRE.
            n2_mode="nemo_bn2",
            n2_eos_form="teos10",
            buoyancy_timing="pre_mixing",
            shear_production="pre_solve",
            prandtl_mode="nemo_ri",
            positivity="floor",
            tke_surface_bc_level="nemo_z0",
            tke_buoyancy_sink="nemo_explicit",
            tke_dry_wmask=True,
            kappaM_max=float("inf"),
            tke_preclosure_coeff_source="carried_previous_step",
            tke_matrix_evaluation="nemo_literal",
            tke_solver_evaluation="nemo_literal",
            tke_etau_exponential_evaluation="jax_expression",
            tke_htau_evaluation="jax_expression",
            tke_mxl_raw_evaluation="factored",
            # Card-owned selector: GYRE chooses nemo_literal, ORCA2 retains
            # the vectorized parent arm, and non-TKE cards pass None.
            tke_langmuir_evaluation=(
                tke_langmuir_evaluation
                if tke_langmuir_evaluation is not None
                else config.physics.vertical_mixing.tke.tke_langmuir_evaluation
            ),
            tke_shear_evaluation_stage="step_entry",
            # Decision 36 (user, 2026-09-12): NEMO's shear production
            # statement, not legoESM's legacy centred one.  zdfsh2.f90:83-114
            # (R59TKE ppsrc) forms sh2 at the uw/vw faces from the product of
            # the Kmm and Kbb face velocity differences, the viscosity SUMMED
            # on the two faces, and the live stretched face metric
            # e3w_1d*(1+r3u); stprk3.f90:168 calls zdf_phy(kstp, Nbb, Nbb,
            # Nrhs), so both levels are the step-entry state.  Round 61
            # measured the legacy statement 4.1e-8 off NEMO in every wet
            # interface while every other closure operand agreed to 3e-17.
            # The DINO NEMO card selects nemo_face_native (its leap-frog
            # integrator carries the before-level state); under RK3 both
            # factors are the step-entry velocities, which is the now2 variant
            # (the model refuses nemo_face_native without a before state).
            tke_shear_production="nemo_face_native_now2",
            tke_shear_avm_weighting="nemo_face",
            tke_shear_metric_source="nemo_qco_live_face",
            # RK3 has no leapfrog eta-before carrier; the QCO live metric is
            # reconstructed at the current stage from the same raw ladder.
            tke_n2_evaluation_stage="step_entry",
            # stprk3.F90:154-181 evaluates the closure N2 at Nbb before any
            # stage.  On RK3 the canonical nemo_before operand is the same
            # whole-step entry tracer used by the EVD twin below.
            tke_n2_time_level="nemo_before",
            # Main's shared GYRE path routed zdf_sh2 through the whole-step
            # entry sea level.  Resolved cards override this explicitly.
            nemo_sh2_step_entry_ssh=True,
        )
        physics = config.physics._replace(
            vertical_mixing=config.physics.vertical_mixing._replace(
                tke=tke, vmix_background_mode="nemo_max_floor"
            ),
            convection=OceanConvectionConfig(
                scheme="enhanced_diffusion",
                enhanced_diffusion=EnhancedDiffusionConfig(
                    K_conv=100.0,
                    nu_conv=100.0,
                    K_bg=0.0,
                    nu_bg=0.0,
                    smooth_transition=False,
                    n2_mode="nemo_bn2",
                    n2_eos_form="teos10",
                    n2_threshold=-1.0e-12,
                    two_level_trigger=True,
                    # zdfevd.f90:107-110 REPLACES the assembled avt by
                    # rn_evd where the trigger fires (zdfphy.f90:359 runs it
                    # AFTER the closure copy at :348-351), and :121/:133-135
                    # does the same to avm because this deck sets
                    # nn_evdm = 1 (gyre_omip_l2_namelist_cfg namzdf) --
                    # which is what nu_conv = K_conv = rn_evd = 100 states.
                    evd_composition="nemo_replace",
                    # RK3 stprk3.F90:154-181 computes rn2b on Nbb, copies
                    # rn2=rn2b, and calls zdf_phy(Nbb,Nbb) before any stage.
                    # The canonical NEMO time-level option therefore samples
                    # the whole-step entry tracer for both EVD trigger arms.
                    evd_n2_time_level="nemo_now_before",
                ),
            ),
            shortwave_penetration=ShortwavePenetrationConfig(
                scheme="nemo_qsr_2bd", water_type="I",
                nemo_time_step_s=14400.0,
                nemo_qsr_kbb_live_stretch=True,
            ),
            mle=None,
        )
        return config._replace(
            physics=physics,
            eos_depth="geometric",
            tracer_time_integrator="rk3_ws",
            vertical_momentum_scheme="nemo_advective",
            zad_bottom_face_mask="nemo_faithful",
            zad_qco_evaluation="nemo_literal",
            # stprk3.f90:225 -> stp2d.f90:149 -> stp2d.f90:153: NEMO's RK3
            # program leaves the PREVIOUS step's linear extrapolation in the
            # after slot, and that is what the first wzv call's scale-factor
            # term is built from.  STATED here, never inferred from the time
            # integrator or any other field (decision 75).
            nemo_first_wzv_after_ssh="rk3_extrapolated_carried",
            wzv_call2_evaluation="nemo_literal",
            # Round 163 (Decision 55, note AT): GYRE-zco's own measured,
            # landed choice -- explicit here, not inferred from EOS or any
            # other field.  ORCA2-zps specializes this SAME branch below and
            # overrides it back to False, because it resolves the identical
            # program but has never been measured under it.
            nemo_stage_momentum_wzv_split=True,
            nemo_qsr_stage3_kmm_source_association=True,
            vmix_eos_use_config_rho0=True,
            vorticity_scheme="ene_total",
            # key_qco e3f_vor = e3f_0vor*(1+r3f); dom_qco_r3c_RK3 builds
            # r3f from the four-cell surface-weighted SSH average
            # (domqco.F90:233-246), not the generic vertex minimum.
            # Resolved nn_e3f_typ=0: e3f_0vor is the masked four-cell
            # reference sum divided by four, with live r3f applied only at
            # fully wet F points (dynvor.F90:918-950).
            een_e3f_scheme="nemo_avg4",
            # dynvor.F90:518-535 carries e2u/e1v into the transport operands
            # and divides the final U/V terms by e1u/e2v.
            een_metric_weighting="nemo",
            # Resolved ln_dynvor_msk=.false.: keep coastal relative
            # vorticity live instead of Neumann-filling the F-point q field.
            een_q_boundary="nemo_live",
            coriolis_scheme="explicit_ab2",
            # GYRE's np_ENE dyn_cor_2D is subcycled live: subtract the Kmm
            # ENE Coriolis from zu_frc, then reapply it to every AB3 mid-step
            # velocity (dynspg_ts.F90:359,689; nn_bt_flt=3).
            barotropic_coriolis_split="live",
            lateral_viscosity_operator="nemo_div_curl",
            lateral_viscosity_mask_levels="surface",
            lateral_viscosity_e3_weighting="nemo_e3",
            surface_stress_implicit=True,
            bbl_adv_option=bbl_adv_option,
            bbl_gamma_s=bbl_gamma_s,
            bbl_diffusive_option=bbl_diffusive_option,
            bbl_aht_m2_s=bbl_aht_m2_s,
            # NEMO's e3w(Kmm) implicit-solve divisor (trazdf.F90:219-221,
            # dynzdf.F90:200-203) comes WITH this identity -- it is not a
            # separate flag, because NEMO has no such switch.  Same removal as
            # the shared _model_config above; the GYRE card runs the same
            # routine, so it takes the same fix.
            zdf_implicit_solver_evaluation="nemo_literal",
            # GYRE resolves ln_non_lin=T + ln_drgimp=T together with
            # ln_dynspg_ts=T.  NEMO owns this as one composition: frozen Kmm
            # rCdU_bot in the explicit external-mode substeps, the baroclinic
            # residual correction, and the bottom-cell implicit dynzdf
            # diagonal (zdfdrg.F90:138-190; dynspg_ts.F90:699-705,1584-1643;
            # dynzdf.F90:148-160,293-305).  These are the already-canonical
            # DINO options, selected as a bundle rather than a GYRE-only
            # reimplementation.
            zdf_drag_in_matrix=True,
            zdf_baroclinic_only=True,
            barotropic_drag_substep=True,
            use_conservation_fixer=False,
            # GYRE HAS NO SALT FLUX.  usrdef_sbc.f90:160 is
            # `sfx (ji,jj) = 0.0_wp   ! no salt flux`, and the card compiles
            # key_qco (cpp_GYRE_OMIP_L2_P3_SM_YRPERT.fcm:1), so evaporation
            # minus precipitation is carried by the cell VOLUME and by nothing
            # else.  legoESM's library default is a VIRTUAL SALT FLUX -- a
            # salinity source the oracle does not have -- so the card selects
            # the volume channel HERE rather than leaving every harness to
            # remember a _replace.  Leaving it to the harnesses is what put two
            # programs on one card: the certified kt=1..10 gate applied the
            # pair, the from-rest year harness did not, and the two receipts
            # then disagreed about the same step.
            #
            # fix_eta_drift: OFF (decision 35, ASKED, user 2026-09-11: "no
            # hidden extras -- a fixer could hide model errors").  NEMO adds
            # emp LOCALLY: sshwzv.f90:137 `pssh(:,:,Kaa) = ( pssh(:,:,Kbb) -
            # rDt * ( r1_rho0 * emp(:,:) + zhdiv(:,:) ) ) * ssmask(:,:)` and,
            # inside the barotropic loop, dynspg_ts.f90:553; it has no
            # global projection anywhere in its free-surface path.  legoESM's
            # fix_eta_drift is a global uniform eta shift NEMO lacks (Rule 9).
            # On this card it corrected nothing -- NEMO de-means the card's
            # own emp (usrdef_sbc.f90:151-157; area mean 5.5e-22 kg/m2/s) --
            # and seeded a 4.3e-19 m / 1.4e-14 K difference at kt=2 (card
            # reconciliation receipt, section 7).  The model admits the
            # unprojected real_freshwater pair only under nemo_literal
            # barotropic continuity, where the source enters eta by NEMO's
            # own substep statement; this card selects that continuity below.
            freshwater_closure="real_freshwater",
            fix_eta_drift=False,
            barotropic=config.barotropic._replace(
                nemo_barotropic_filter_alpha=nemo_barotropic_filter_alpha,
                barotropic_diffusion_alpha=0.0,
                barotropic_face_depth="nemo_ssh_avg",
                barotropic_continuity_evaluation="nemo_literal",
                barotropic_transport_accumulation_evaluation="nemo_literal",
                barotropic_seed_face_depth="nemo_ssh_avg",
                barotropic_seed_evaluation="nemo_literal",
                # DECISION 90 (user): no default, every card states it, and
                # a NEMO card states NEMO's form (stp2d.f90:178-186).
                barotropic_slow_forcing_depth_evaluation="nemo_literal",
                # dynspg_ts.F90:484-500 seeds the window from the CARRIED
                # uu_b/vv_b (oce.F90:39,99), not from a 3-D reduction.
                nemo_prognostic_barotropic_state=True,
                barotropic_pgf_evaluation="nemo_literal",
                barotropic_coriolis="ene_metric",
                barotropic_een_seed="nemo_kmm",
                barotropic_een_coefficient_evaluation="nemo_literal",
                barotropic_reconcile_target="velocity_avg",
                nemo_stage_mean_imposition=True,
            ),
        )

    return reference_ocean_config(
        constants=NEMO_CONSTANTS_CONFIG,
        # Certified cards keep the masks their records were made with; moving
        # them to NEMO's 3-D masks is a re-certification, not done here.
        lateral_viscosity_mask_levels="surface",
        # Resolved ln_TEOS10=.true.; NEMO 5.0.2 eosbn2.F90:1920-2108
        # selects the Roquet TEOS-10 coefficient table and :260-288 evaluates it.
        eos="nemo_teos10",
        # eosbn2.F90:253-258 passes the live geometric gdept to the polynomial;
        # do not recover depth from legoESM's iterated in-situ pressure.
        eos_depth="geometric",
        tracer_advection="fct2",
        # NEMO key_RK3: stprk3_stg.F90:112-249,519-559 restarts tracer
        # stages from Kbb with dt/3, dt/2, and dt.
        tracer_time_integrator="rk3_ws",
        momentum_advection="flux_form",
        # dynadv_up3.F90:166,169-170 -- the NEMO-referenced UP3 arm (the
        # T-point fluxes select the upwind curvature by the advected-
        # velocity pair).  See UP3_REFERENCE_SELECTOR.
        momentum_flux_scheme="nemo_up3",
        momentum_time_integrator="rk3_ws",
        # key_RK3 is a single scheme identity: Kmm transports + two-step FCT
        # + per-stage external-mode correction + distinct un_adv/hu transport.
        # NEMO exposes no switches for these internals (stprk3_stg.F90:
        # 257-274,433-446), so legoESM exposes none either.
        # ln_dynadv_up3 dispatches to dynadv_up3 (dynadv.F90:87-89); its
        # vertical UP3 flux is dynadv_up3.F90:239-365. dynzad is dead here.
        vertical_momentum_scheme="nemo_up3",
        # NEMO 5.0.2 dynhpg.F90:117-123 dispatches ln_hpg_sco (the resolved
        # value on both cards) to hpg_sco, not hpg_djc.  The canonical
        # nemo_sco option transcribes its recurrence at :340-390.
        pgf_scheme="nemo_sco",
        pgf_quadrature="nemo_trapezoid",
        barotropic_solver="explicit_substep",
        barotropic_time_filter=barotropic_time_filter,
        nemo_barotropic_filter_alpha=nemo_barotropic_filter_alpha,
        n_barotropic_substeps=n_barotropic_substeps,
        barotropic_face_depth="nemo_ssh_avg",
        barotropic_continuity_evaluation="nemo_literal",
        barotropic_transport_accumulation_evaluation="nemo_literal",
        barotropic_seed_face_depth="nemo_ssh_avg",
        barotropic_seed_evaluation="nemo_literal",
        # DECISION 90 (user, 2026-10-04): the field has no default and every
        # card states it; a NEMO card states NEMO's form.  stp2d.f90:178-179
        # (vector) / :183-184 (flux) weight the slow forcing with the
        # REFERENCE face thickness and divide by the stored reciprocal
        # r1_hu_0 -- no sea-surface stretching anywhere in it.  On a
        # full-step mesh this equals the per-level minimum of the two live
        # thicknesses (one per-face scalar cancels); over partial cells it
        # does not, which is what the seamount cards measured.
        barotropic_slow_forcing_depth_evaluation="nemo_literal",
        # dynspg_ts.F90:484-500 seeds the window from the CARRIED uu_b/vv_b
        # (oce.F90:39,99), not from a 3-D reduction.
        nemo_prognostic_barotropic_state=True,
        barotropic_pgf_evaluation="nemo_literal",
        # NEMO commits the primary velocity-weighted uu_b(Kaa) into the RK3
        # prognostic velocity (dynspg_ts.F90:845-847;
        # stprk3_stg.F90:433-446).  The distinct un_adv transport time mean
        # remains the tracer-flux operand at stprk3_stg.F90:257-274; it is not
        # a prognostic-velocity frame.
        barotropic_reconcile_target="velocity_avg",
        # This is numerical diffusion in the free-surface equation, not
        # NEMO's similarly named time-filter alpha.  The oracle has no such
        # stabilizer, so Rule 9 requires an exact zero on certified cards.
        barotropic_diffusion_alpha=0.0,
        # DECISION 19, asked and answered by the user ("Do as NEMO does"):
        # both tanks resolve ln_drgimp = T (lock_kt1_10/ocean.output:560,
        # overflow_kt1_10/ocean.output:672) and ln_dynspg_ts = T (:752, :869),
        # so NEMO takes the branch that removes the barotropic velocity from
        # the implicit vertical solve on every level -- their own compiled arm
        # at tests/<CARD>_OMIP_L1_P3_R33ZDF/BLD/ppsrc/nemo/dynzdf.f90:186-191.
        # legoESM did not, and that was a transcription gap, not a choice.
        #
        # The companion statement at :192-200, which adds the barotropic
        # bottom stress back at the deepest wet level, is EXACTLY ZERO on
        # these two cards and is therefore not transcribed here: rCdU_bot in
        # each card's own round-33 record is 0.0 on every owned cell (0 of 390
        # on LOCK, 0 of 606 on OVERFLOW).  GYRE's is 5.0e-05 on 600 of 704, so
        # it is live there -- and there it is already carried, by
        # zdf_drag_in_matrix, which stays OFF here because nothing on these
        # cards needs it.
        zdf_baroclinic_only=True,
        bbl_adv_option=bbl_adv_option,
        bbl_gamma_s=bbl_gamma_s,
        adaptive_implicit_vertadv=True,
        implicit_vertical_mixing=True,
        # NEMO's e3w(Kmm) implicit-solve divisor (trazdf.F90:219-221,
        # dynzdf.F90:200-203) comes WITH this identity — it is not a
        # separate flag, because NEMO has no such switch.
        zdf_implicit_solver_evaluation="nemo_literal",
        A_h=0.0,
        B_h=0.0,
        C_smag=0.0,
        C_smag_lap=0.0,
        C_leith=0.0,
        K_h=0.0,
        K_bih=0.0,
        A_v=1.0e-4,
        K_v=0.0,
        bottom_drag_r=0.0,
        gm_redi=None,
        bbl_diffusive_option=bbl_diffusive_option,
        bbl_aht_m2_s=bbl_aht_m2_s,
        physics=None,
        normalize_freshwater=False,
        use_conservation_fixer=False,
        fix_eta_drift=False,
        freeze_floor=False,
    )


def _resolved_auto_substeps(grid, bathymetry, dt_s: float) -> int:
    """Resolve NEMO ``ln_bt_auto`` on the actual T-cell depth and metric.

    NEMO computes ``zcu`` pointwise and takes its maximum before the ceiling
    (``dynspg_ts.F90:1223-1240``).  Keeping depth and metric paired avoids the
    global-max upper bound used by callers that lack collocated arrays.
    """

    wet = np.asarray(bathymetry) > 0.0
    inverse_metric = (
        np.asarray(grid.dx_T, dtype=np.float64) ** -2
        + np.asarray(grid.dy_T, dtype=np.float64) ** -2
    )
    if inverse_metric.shape != wet.shape:
        inverse_metric = np.broadcast_to(inverse_metric, wet.shape)
    courant_factor = np.asarray(bathymetry, dtype=np.float64) * inverse_metric
    return nemo_auto_substeps(
        dt_s,
        1.0,
        float(np.max(courant_factor[wet], initial=0.0)),
        float(NEMO_CONSTANTS_CONFIG.g),
        cmax=0.8,
    )


def _closed_box_mask(n_lat: int, n_lon: int) -> jnp.ndarray:
    mask = jnp.ones((n_lat, n_lon), dtype=jnp.float64)
    mask = mask.at[(0, -1), :].set(0.0)
    return mask.at[:, (0, -1)].set(0.0)


# The 31-value arrays are the fp64 records certified from the running
# ``usrdef_zgr.F90:93-175`` MI96 construction in lane 2 phase 1.  Re-evaluating
# LOG(COSH()) with NumPy libm misses the oracle's immutable 1e-15 pointwise bar;
# pinning the source-produced ladder preserves the NEMO arithmetic instead of
# weakening the bar.  The card executes the first 30 wet records; record 31 is
# NEMO's permanently dry dummy bottom level.
_GYRE_E3T_1D = np.asarray([
    10.003514801805068, 10.26472604769333, 10.653529090795246,
    11.231608712113939, 12.08969824829228, 13.360330096794087,
    15.23507363590079, 17.986499995084273, 21.993282036775668,
    27.762634353116596, 35.93635369855406, 47.254890225334634,
    62.44322808843981, 81.98917271094399, 105.83539858887082,
    133.10877001399524, 162.09543281938386, 190.599631250789,
    216.5654109595439, 238.6192469742948, 256.2608904106037,
    269.7067692950918, 279.5807802413228, 286.63508275979984,
    291.5762701420572, 294.9895332266615, 297.32472884315484,
    298.9118390394151, 299.98567369315606, 300.7100172156124,
    301.0986264392159,
], dtype=np.float64)
_GYRE_E3W_1D = np.asarray([
    9.950530581805197, 10.121161817424081, 10.43988191757876,
    10.914048646553056, 11.61852705940396, 12.66309229154649,
    14.207337494218677, 16.480319826389632, 19.804482396370304,
    24.620543509582376, 31.504122360713666, 41.15480650087369,
    54.32592726687034, 71.6584856658713, 93.40817408802695,
    119.13338905771104, 147.5206037556743, 176.54727935722144,
    204.00592227790025, 228.13252600238502, 247.99143632415962,
    263.47513523883026, 275.04366416278845, 283.4138796274283,
    289.33002250128766, 293.4427044280478, 296.26873304279707,
    298.19518745505684, 299.50127253556275, 300.38349000569724,
    300.97790853013066,
], dtype=np.float64)
_GYRE_GDEPT_1D = np.asarray([
    4.975265290902598, 15.09642710832668, 25.53630902590544,
    36.450357672458495, 48.068884731862454, 60.731977023408945,
    74.93931451762762, 91.41963434401725, 111.22411674038756,
    135.84466024996993, 167.3487826106836, 208.5035891115573,
    262.8295163784276, 334.4880020442989, 427.8961761323259,
    547.0295651900369, 694.5501689457112, 871.0974483029327,
    1075.103370580833, 1303.235896583218, 1551.2273329073776,
    1814.7024681462078, 2089.7461323089965, 2373.160011936425,
    2662.4900344377124, 2955.9327388657603, 3252.2014719085573,
    3550.396659363614, 3849.897931899177, 4150.281421904874,
    4451.259330435005,
], dtype=np.float64)
_GYRE_GDEPW_1D = np.asarray([
    0.0, 10.003514801805068, 20.268240849498397, 30.921769940293643,
    42.15337865240758, 54.24307690069986, 67.60340699749395,
    82.83848063339474, 100.82498062847901, 122.81826266525468,
    150.58089701837127, 186.51725071692533, 233.77214094225997,
    296.2153690306998, 378.20454174164377, 484.0399403305146,
    617.1487103445098, 779.2441431638937, 969.8437744146827,
    1186.4091853742266, 1425.0284323485214, 1681.289322759125,
    1950.996092054217, 2230.57687229554, 2517.21195505534,
    2808.788225197397, 3103.7777584240584, 3401.1024872672133,
    3700.0143263066284, 3999.9999999997844, 4300.710017215397,
], dtype=np.float64)


def gyre_vertical_ladder() -> dict[str, np.ndarray]:
    """Return copies of the source-produced 31-record GYRE MI96 ladder."""

    return {
        "e3t_1d": _GYRE_E3T_1D.copy(),
        "e3w_1d": _GYRE_E3W_1D.copy(),
        "gdept_1d": _GYRE_GDEPT_1D.copy(),
        "gdepw_1d": _GYRE_GDEPW_1D.copy(),
    }


def gyre_horizontal_coordinates(
    namelist: GyreResolvedNamelist = GYRE_SHIPPED_NAMELIST,
) -> dict[str, np.ndarray]:
    """Transcribe the resolved GYRE T/U/V/F coordinates and beta-plane f."""

    validate_gyre_namelist(namelist)
    nx = 30 * namelist.nn_GYRE + 2
    ny = 20 * namelist.nn_GYRE + 2
    radius = float(NEMO_CONSTANTS_CONFIG.R_earth)
    omega = float(NEMO_CONSTANTS_CONFIG.Omega)
    rad = np.pi / 180.0
    spacing = 106000.0 / float(namelist.nn_GYRE)
    spacing_deg = spacing / (radius * rad)
    sin_alpha = -math.sqrt(2.0) * 0.5
    cos_alpha = math.sqrt(2.0) * 0.5
    lon0 = -85.0 + cos_alpha * spacing_deg * (ny - 2)
    lat0 = 29.0 + sin_alpha * spacing_deg * (ny - 2)
    i_m05 = np.arange(nx, dtype=np.float64) - 0.5
    i_m0 = np.arange(nx, dtype=np.float64)
    j_m05 = np.arange(ny, dtype=np.float64) - 0.5
    j_m0 = np.arange(ny, dtype=np.float64)

    def stagger(i, j):
        lon = lon0 + i[None, :] * spacing_deg * cos_alpha
        lon = lon + j[:, None] * spacing_deg * sin_alpha
        lat = lat0 - i[None, :] * spacing_deg * sin_alpha
        lat = lat + j[:, None] * spacing_deg * cos_alpha
        return lon, lat

    glamt, gphit = stagger(i_m05, j_m05)
    glamu, gphiu = stagger(i_m0, j_m05)
    glamv, gphiv = stagger(i_m05, j_m0)
    glamf, gphif = stagger(i_m0, j_m0)
    beta = 2.0 * omega * math.cos(rad * 29.0) / radius
    f0 = 2.0 * omega * math.sin(rad * 15.0)

    def coriolis(lat):
        return f0 + beta * np.abs(lat - 15.0) * rad * radius

    return {
        "glamt": glamt, "glamu": glamu, "glamv": glamv, "glamf": glamf,
        "gphit": gphit, "gphiu": gphiu, "gphiv": gphiv, "gphif": gphif,
        "ff_t": coriolis(gphit), "ff_f": coriolis(gphif),
    }


def _gyre_grid(namelist: GyreResolvedNamelist = GYRE_SHIPPED_NAMELIST):
    """Build the source-rotated resolved Cartesian C-grid."""

    source = gyre_horizontal_coordinates(namelist)
    ny, nx = source["gphit"].shape
    spacing = 106000.0 / float(namelist.nn_GYRE)
    grid = create_beta_plane_cgrid_geometry(
        ny, nx, dx_m=spacing, dy_m=spacing, f0=0.0, beta=0.0,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        cartesian_pseudo_lat=True, dtype=jnp.float64,
    )
    radians = np.pi / 180.0
    rotation = math.sqrt(2.0) * 0.5
    # The redundant west/south face layouts add one model face beyond the
    # native NEMO A2D arrays.  Their interior records are the exact source
    # staggerings; boundary extras are affine continuations and are walled.
    f_u_native = (
        2.0 * float(NEMO_CONSTANTS_CONFIG.Omega)
        * np.sin(15.0 * radians)
        + 2.0 * float(NEMO_CONSTANTS_CONFIG.Omega)
        * math.cos(29.0 * radians)
        / float(NEMO_CONSTANTS_CONFIG.R_earth)
        * np.abs(source["gphiu"] - 15.0) * radians
        * float(NEMO_CONSTANTS_CONFIG.R_earth)
    )
    f_u = np.concatenate([f_u_native, f_u_native[:, -1:] + (
        f_u_native[:, -1:] - f_u_native[:, -2:-1])], axis=1)
    f_v = np.concatenate([
        source["ff_f"][:1] - (source["ff_f"][1:2] - source["ff_f"][:1]),
        source["ff_f"],
    ], axis=0)
    return grid._replace(
        lat_T=jnp.asarray(source["gphit"] * radians, dtype=jnp.float64),
        lon_T=jnp.asarray(source["glamt"] * radians, dtype=jnp.float64),
        f_T=jnp.asarray(source["ff_t"], dtype=jnp.float64),
        f_u=jnp.asarray(f_u, dtype=jnp.float64),
        f_v=jnp.asarray(f_v, dtype=jnp.float64),
        ff_f=jnp.asarray(source["ff_f"], dtype=jnp.float64),
        cos_alpha_u=jnp.full((ny, nx + 1), rotation, dtype=jnp.float64),
        sin_alpha_u=jnp.full((ny, nx + 1), rotation, dtype=jnp.float64),
        cos_alpha_v=jnp.full((ny + 1, nx), rotation, dtype=jnp.float64),
        sin_alpha_v=jnp.full((ny + 1, nx), rotation, dtype=jnp.float64),
        native_lat_T_deg=jnp.asarray(source["gphit"], dtype=jnp.float64),
    )


def _gyre_initial_profiles(depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scalar-libm transcription of ``usrdef_istate.F90:62-76``."""

    def profile(d):
        w1 = (-math.tanh((500.0 - d) / 150.0) + 1.0) / 2.0
        w2 = (-math.tanh((d - 500.0) / 150.0) + 1.0) / 2.0
        t = ((16.0 - 12.0 * math.tanh((d - 400.0) / 700.0)) * w1
             + (15.0 * (1.0 - math.tanh((d - 50.0) / 1500.0))
                - 1.4 * math.tanh((d - 100.0) / 100.0)
                + 7.0 * (1500.0 - d) / 1500.0) * w2)
        s = ((36.25 - 1.13 * math.tanh((d - 305.0) / 460.0)) * w1
             + (35.55 + 1.25 * (5000.0 - d) / 5000.0
                - 1.62 * math.tanh((d - 60.0) / 650.0)
                + 0.2 * math.tanh((d - 35.0) / 100.0)
                + 0.2 * math.tanh((d - 1000.0) / 5000.0)) * w2)
        return t, s

    values = np.asarray([profile(float(d)) for d in depth_m], dtype=np.float64)
    return values[:, 0], values[:, 1]


def _cartesian_grid(n_lon: int, spacing_m: float):
    # NEMO usrdef_hgr: T positions are dx*(-0.5 + global_index-1), in km.
    return create_beta_plane_cgrid_geometry(
        3,
        n_lon,
        dx_m=spacing_m,
        dy_m=spacing_m,
        f0=0.0,
        beta=0.0,
        x_origin_m=-spacing_m,
        y_origin_m=-spacing_m,
        cartesian_pseudo_lat=False,
        dtype=jnp.float64,
    )


def _native_initial_state(
    grid, z_coord, bathymetry, x_km, cold, warm, front_km
):
    surface_wet = bathymetry > 0.0
    state = rest_state_latlon_cgrid_ocean(
        grid,
        z_coord,
        T_water_init_C=warm,
        T_deep=warm,
        S_uniform=35.0,
        H_max=float(z_coord.H_max),
        land_mask_override=surface_wet,
        H_bathy_override=bathymetry,
        nemo_prognostic_barotropic_velocity=True,
    )
    active = jnp.asarray(z_coord.is_active) & surface_wet[..., None]
    temperature = jnp.where(x_km[..., None] <= front_km, cold, warm)
    temperature = jnp.where(active, temperature, 0.0).astype(jnp.float64)
    salinity = jnp.where(active, 35.0, 0.0).astype(jnp.float64)
    return state._replace(
        T=state.T.replace(data=temperature),
        S=state.S.replace(data=salinity),
    )


def build_lock_exchange_zco_card() -> NEMOTestcaseCard:
    """Certified LOCK_EXCHANGE: 64 km x 20 m, flat full-step z coordinate."""

    grid = _cartesian_grid(130, 500.0)
    x_km = jnp.broadcast_to(
        jnp.asarray((np.arange(130, dtype=np.float64) - 0.5) * 0.5)[None, :],
        (3, 130),
    )
    wet = _closed_box_mask(3, 130)
    bathymetry = wet * 20.0
    z_ref = create_z_star_from_thicknesses(
        jnp.full((20,), 1.0),
        t_depth_ref_m=np.arange(20, dtype=np.float64) + 0.5,
        # mesh_mask.nc:e3w_1d(1:20) is exactly 1 m on the shipped case.
        nemo_e3w_0_m=np.broadcast_to(
            np.ones(20, dtype=np.float64), (3, 130, 20)),
    )
    bottom = jnp.where(wet > 0.0, 19, -1)
    z_coord = create_full_step_coordinate(z_ref, bottom)
    state = _native_initial_state(
        grid, z_coord, bathymetry, x_km, 5.0, 30.0, 32.0
    )
    # ln_bt_fw=T, nn_bt_flt=3, rn_bt_alpha=.07: dynspg_ts.F90:199-226,
    # 536-553,1676-1711. The canonical option carries substep history.
    model_config = _model_config(
        barotropic_time_filter="nemo_ab3am4",
        nemo_barotropic_filter_alpha=0.07,
        n_barotropic_substeps=_resolved_auto_substeps(grid, bathymetry, 1.0),
        bbl_adv_option=0,
        bbl_gamma_s=0.0,
        bbl_diffusive_option=0,
        bbl_aht_m2_s=0.0,
        whole_step_identity="lane1_flux_up3",
        tke_langmuir_evaluation=None,
    )
    # The literal external-mode bundle on this flux-form tank: its kt=1-10
    # NEMO-record distances are equal with and without it (2026-10-17).
    model_config = model_config._replace(barotropic=model_config.barotropic._replace(
        nemo_literal_external_mode_flux_form=True))
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=wet,
        initial_state=state,
    )
    card = NEMOTestcaseCard(
        "LOCK_EXCHANGE-zco", recipe, 1.0, 61200, 1, 0, 0, 0.0, 0.0
    )
    validate_nemo_testcase_card(card)
    return card


def build_overflow_zps_card() -> NEMOTestcaseCard:
    """Certified OVERFLOW: tanh bathymetry with z partial bottom cells."""

    grid = _cartesian_grid(202, 1000.0)
    wet = _closed_box_mask(3, 202)
    # Static source geometry: evaluate with host fp64 libm, matching the NEMO
    # Fortran initialization rather than XLA's target-specific tanh lowering.
    x_1d_km = np.arange(202, dtype=np.float64) - 0.5
    x_km = jnp.broadcast_to(jnp.asarray(x_1d_km)[None, :], (3, 202))
    # Scalar libm ``tanh`` matches the gfortran oracle's call bit-for-bit;
    # NumPy's vector tanh differs by one bathymetry ULP in one column.
    depth_1d = np.asarray(
        [500.0 + 0.5 * 1500.0 * (1.0 + math.tanh((x - 40.0) / 7.0))
         for x in x_1d_km],
        dtype=np.float64,
    )
    depth = jnp.broadcast_to(jnp.asarray(depth_1d)[None, :], (3, 202))
    bathymetry = jnp.where(wet > 0.0, depth, 0.0)
    _gdept_1d = 10.0 + 20.0 * np.arange(100, dtype=np.float64)
    z_ref = create_z_star_from_thicknesses(
        jnp.full((100,), 20.0),
        t_depth_ref_m=_gdept_1d,
        # tests/OVERFLOW/MY_SRC/usrdef_zgr.F90:157-168 leaves gdept/e3w on the
        # uniform reference ladder under ld_zps, so mesh_mask.nc:e3w_0 is
        # exactly 20 m in every column INCLUDING the partial-bottom ones.
        # Carry the source operands on that 1-D ladder: both dynhpg (which
        # must not reconstruct W spacing from the clipped T-cell thickness)
        # and the raw-W ZDF/wAimp consumers read this one field.
        nemo_gdept_0_m=_gdept_1d,
        nemo_e3w_0_m=np.full((100,), 20.0, dtype=np.float64),
    )
    z_coord = create_partial_cell_coordinate(
        z_ref, bathymetry, bottom_index_rule="nemo_tpoint"
    )
    # Exact unmasked BBL face scale factors from this test case's source.
    # usrdef_zgr.F90:171-186 starts every e3t at 20 m, replaces the bottom
    # and first-below-bottom records by the partial thickness, then (the
    # bathymetry increases monotonically in i and is identical in j) assigns
    # e3u=e3v=e3t at the west/south source column.  trabbl.F90:529-531 later
    # gathers these arrays at BOTH adjacent bottom indices, including a level
    # below the shallower wet column; masked h_partial cannot reconstruct it.
    _h_partial = np.asarray(z_coord.h_partial, dtype=np.float64)
    _bottom = np.asarray(z_coord.bottom_level, dtype=np.int32)
    _raw_e3t = np.broadcast_to(
        np.asarray(z_coord.dz_ref, dtype=np.float64), _h_partial.shape
    ).copy()
    for _j, _i in np.argwhere(_bottom >= 0):
        _k = int(_bottom[_j, _i])
        _raw_e3t[_j, _i, _k] = _h_partial[_j, _i, _k]
        if _k + 1 < _raw_e3t.shape[-1]:
            _raw_e3t[_j, _i, _k + 1] = _h_partial[_j, _i, _k]
    z_coord = z_coord._replace(
        nemo_e3t_0=jnp.asarray(_raw_e3t),
        nemo_bbl_e3u_0=jnp.asarray(_raw_e3t[:, :-1, :]),
        nemo_bbl_e3v_0=jnp.asarray(_raw_e3t[:-1, :, :]),
    )
    # NEMO clips the analytic input depth onto its zps bottom-cell geometry;
    # the model water-column depth is therefore the sum of the executed cells.
    effective_bathymetry = jnp.sum(z_coord.h_partial, axis=-1)
    state = _native_initial_state(
        grid, z_coord, effective_bathymetry, x_km, 10.0, 20.0, 20.0
    )
    # ln_bt_fw=T, nn_bt_flt=1, rn_bt_alpha=0: dynspg_ts.F90:1058-1080,
    # 1676-1711. The canonical option re-runs the cold-start ramp each step.
    model_config = _model_config(
        barotropic_time_filter="nemo_boxcar1_ab3",
        nemo_barotropic_filter_alpha=0.0,
        n_barotropic_substeps=_resolved_auto_substeps(
            grid, effective_bathymetry, 10.0
        ),
        bbl_adv_option=2,
        bbl_gamma_s=20.0,
        bbl_diffusive_option=0,
        bbl_aht_m2_s=1000.0,
        whole_step_identity="lane1_flux_up3",
        tke_langmuir_evaluation=None,
    )
    # The literal external-mode bundle on this flux-form tank: its kt=1-10
    # NEMO-record distances are equal with and without it (2026-10-17).
    model_config = model_config._replace(barotropic=model_config.barotropic._replace(
        nemo_literal_external_mode_flux_form=True))
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=wet,
        initial_state=state,
    )
    # The shared canonical BBL implementation lives in ocean.physics.bbl_adv;
    # these pins let the phase-2 fidelity harness select it without solver glue.
    card = NEMOTestcaseCard(
        "OVERFLOW-zps", recipe, 10.0, 6120, 1, 2, 0, 1000.0, 20.0
    )
    validate_nemo_testcase_card(card)
    return card


def build_gyre_zco_card(
    namelist: GyreResolvedNamelist = GYRE_SHIPPED_NAMELIST,
    *, routing: GYRERouting = GYRE_CARD_ROUTING,
) -> NEMOTestcaseCard:
    """Certified GYRE from a resolved rotated-beta-plane OMIP deck."""

    validate_gyre_namelist(namelist)
    grid = _gyre_grid(namelist)
    ny, nx = grid.n_lat, grid.n_lon
    spacing = 106000.0 / float(namelist.nn_GYRE)
    wet = _closed_box_mask(ny, nx)
    wet_np = np.asarray(wet)
    u_wet_native = wet_np * np.roll(wet_np, -1, axis=1)
    v_wet_native = wet_np * np.roll(wet_np, -1, axis=0)
    area_native = np.asarray(grid.dx_T) * np.asarray(grid.dy_T)
    reference_depth = float(_GYRE_GDEPW_1D[30])
    native_3d = (ny, nx, 30)
    zco_thickness = np.broadcast_to(_GYRE_E3T_1D[:30], native_3d)
    umask_3d = np.broadcast_to(u_wet_native[..., None], native_3d)
    vmask_3d = np.broadcast_to(v_wet_native[..., None], native_3d)
    f_wet_native = u_wet_native * np.roll(u_wet_native, -1, axis=0)
    f_wet_native[-1, :] = 0.0
    fmask_3d = np.broadcast_to(f_wet_native[..., None], native_3d)
    literal_barotropic_operands = NemoEENBarotropicOperands(
        ff_f=np.asarray(grid.ff_f),
        e3u_0=zco_thickness,
        e3v_0=zco_thickness,
        e3f_0=zco_thickness,
        umask=umask_3d,
        vmask=vmask_3d,
        fmask=fmask_3d,
        fe3mask=fmask_3d,
        hu_0=reference_depth * u_wet_native,
        hv_0=reference_depth * v_wet_native,
        hf_0=reference_depth * f_wet_native,
        e1t=np.asarray(grid.dx_T),
        e2t=np.asarray(grid.dy_T),
        e1u=np.asarray(grid.dx_u)[:, 1:],
        e2u=np.asarray(grid.dy_u)[:, 1:],
        e1v=np.asarray(grid.dx_v)[1:],
        e2v=np.asarray(grid.dy_v)[1:],
        e1f=np.full((ny, nx), spacing),
        e2f=np.full((ny, nx), spacing),
    )
    z_ref = create_z_star_from_thicknesses(
        _GYRE_E3T_1D[:30],
        t_depth_ref_m=_GYRE_GDEPT_1D[:30],
        nemo_gdept_0_m=np.broadcast_to(_GYRE_GDEPT_1D[:30], native_3d),
        nemo_gdepw_0_m=np.broadcast_to(_GYRE_GDEPW_1D[:30], native_3d),
        nemo_e3t_0_m=np.broadcast_to(_GYRE_E3T_1D[:30], native_3d),
        nemo_e3w_0_m=np.broadcast_to(_GYRE_E3W_1D[:30], native_3d),
        nemo_hu_0_m=reference_depth * u_wet_native,
        nemo_hv_0_m=reference_depth * v_wet_native,
        nemo_e1e2t_m=area_native,
        nemo_e1e2u_m=area_native,
        nemo_e1e2v_m=area_native,
        nemo_e2u_m=np.full_like(area_native, spacing),
        nemo_e1v_m=np.full_like(area_native, spacing),
        nemo_een_barotropic_m=literal_barotropic_operands,
    )
    # The generic constructor deliberately recovers dz from a cumulative-sum
    # interface ladder.  NEMO stores both source-produced arrays and its
    # ``e3t_1d`` differs from that recovery by several deep-level ULPs.  Retain
    # both certified operands exactly, as NEMO does.
    z_ref = z_ref._replace(
        H_max=float(_GYRE_GDEPW_1D[30]),
        z_half_ref=jnp.asarray(-_GYRE_GDEPW_1D[:31], dtype=jnp.float64),
        dz_ref=jnp.asarray(_GYRE_E3T_1D[:30], dtype=jnp.float64),
    )
    bottom = jnp.where(wet > 0.0, 29, -1)
    z_coord = create_full_step_coordinate(z_ref, bottom)
    bathymetry = wet * _GYRE_GDEPW_1D[30]
    state = rest_state_latlon_cgrid_ocean(
        grid,
        z_coord,
        T_water_init_C=0.0,
        T_deep=0.0,
        S_uniform=0.0,
        H_max=float(_GYRE_GDEPW_1D[30]),
        land_mask_override=wet,
        H_bathy_override=bathymetry,
        nemo_prognostic_barotropic_velocity=True,
    )
    t_profile, s_profile = _gyre_initial_profiles(_GYRE_GDEPT_1D[:30])
    active = np.asarray(z_coord.is_active)
    temperature = np.where(active, t_profile[None, None, :], 0.0)
    salinity = np.where(active, s_profile[None, None, :], 0.0)
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(temperature, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.asarray(salinity, dtype=jnp.float64)),
    )
    # GYRE resolves ln_bt_auto=T from the live depth, metric, timestep, and
    # rn_bt_cmax=.8 (dynspg_ts.F90:1223-1240).  The shipped and r4 operator
    # decks both resolve to 50; compute it so later supported resolutions do
    # not inherit a size-specific literal.
    resolved_substeps = _resolved_auto_substeps(
        grid, bathymetry, namelist.rn_Dt_s)
    model_config = _model_config(
        barotropic_time_filter="nemo_ab3am4",
        nemo_barotropic_filter_alpha=namelist.rn_bt_alpha,
        n_barotropic_substeps=resolved_substeps,
        bbl_adv_option=0,
        bbl_gamma_s=0.0,
        bbl_diffusive_option=0,
        bbl_aht_m2_s=0.0,
        whole_step_identity="gyre_vector_ene_c2",
        tke_langmuir_evaluation="nemo_literal",
    )
    vertical = model_config.physics.vertical_mixing
    vertical = vertical._replace(tke=vertical.tke._replace(
        nemo_sh2_step_entry_ssh=routing.tke_shear_step_entry_ssh))
    shortwave = model_config.physics.shortwave_penetration._replace(
        nemo_qsr_kbb_live_stretch=routing.qsr_kbb_live_stretch)
    model_config = model_config._replace(
        physics=model_config.physics._replace(
            vertical_mixing=vertical, shortwave_penetration=shortwave),
        nemo_qsr_stage3_kmm_source_association=(
            routing.qsr_kmm_source_association),
        vmix_eos_use_config_rho0=routing.vmix_eos_use_config_rho0,
    )
    # stprk3 computes rn2b once from Nbb before zdf_phy, which consumes that
    # field in zdf_mxl, and then passes the same rn2b to ldf_slp.  Keep the
    # mixed-layer recurrence and the slope denominator on that one carried
    # step-entry field instead of evaluating eosbn2 a second time.
    if namelist.ln_dynldf_lap:
        assert namelist.rn_Uv_m_s is not None
        assert namelist.rn_Lv_m is not None
        lateral_viscosity = model_config.lateral_viscosity._replace(
            A_h=0.5 * namelist.rn_Uv_m_s * namelist.rn_Lv_m)
        coefficient_source = "nemo_ldf_c2d"
    else:
        lateral_viscosity = model_config.lateral_viscosity._replace(
            A_h=0.0,
            B_h=0.0,
            C_smag=namelist.rn_csmc,
            C_smag_lap=0.0,
            C_leith=0.0,
        )
        coefficient_source = "nemo_smag_blp"
    model_config = model_config._replace(
        lateral_viscosity=lateral_viscosity,
        lateral_viscosity_coefficient_source=coefficient_source,
        gm_redi=model_config.gm_redi._replace(
            kappa_Redi=0.5 * namelist.rn_Ud_m_s * namelist.rn_Ld_m,
            slope_n2_evaluation="carried_step_entry"),
        physics=model_config.physics._replace(
            shortwave_penetration=(
                model_config.physics.shortwave_penetration._replace(
                    nemo_time_step_s=namelist.rn_Dt_s
                )
            )
        ),
    )
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=wet,
        initial_state=state,
    )
    card = NEMOTestcaseCard(
        "GYRE-zco",
        recipe,
        namelist.rn_Dt_s,
        namelist.nn_itend,
        1,
        0,
        0,
        0.0,
        0.0,
        surface_boundary_condition="gyre_usrdef_sbc",
        resolved_namelist=namelist,
    )
    validate_nemo_testcase_card(card)
    return card


def build_gyre_zco_lane_certified_card(
    namelist: GyreResolvedNamelist = GYRE_SHIPPED_NAMELIST,
) -> NEMOTestcaseCard:
    """The pre-catch-up GYRE program, with all four routes stated."""

    return build_gyre_zco_card(
        namelist, routing=GYRE_LANE_CERTIFIED_ROUTING)


def gyre_surface_boundary_condition(
    card: NEMOTestcaseCard, t_seconds: float
) -> GYRESurfaceBoundaryCondition:
    """Evaluate GYRE's source-defined seasonal SBC on its rotated T grid.

    ``t_seconds`` is NEMO's current ``kt * rn_Dt`` clock, matching
    ``usrdef_sbc.F90:84-107,109-145,161-184``.  Stress is returned in NEMO's
    grid-aligned ocean convention; no atmosphere/ocean sign conversion is
    applied in this transcription receipt.
    """

    if card.case != "GYRE-zco":
        raise ValueError("GYRE seasonal SBC requires the GYRE-zco card")
    lat = jnp.asarray(card.recipe.grid.native_lat_T_deg, dtype=jnp.float64)
    qsr = nemo_gyre_qsr(lat, t_seconds)
    t_star = nemo_gyre_t_star(lat, t_seconds)
    emp_raw = nemo_gyre_emp(lat, t_seconds)
    wet = jnp.asarray(card.recipe.land_mask) > 0.5
    # Runtime substep evidence resolves a subtle ownership point hidden by the
    # source string: glob_2Dsum receives unmasked ``emp``, but excludes GYRE's
    # 104 non-owned boundary-ring cells.  Those are the same cells represented
    # by ``wet=False`` in this cropped 22x32 card.  The oracle kt=1 eta update
    # pins the resulting 600-owned-cell numerator exactly.
    emp = nemo_gyre_zero_mean_emp(emp_raw, wet)
    utau, vtau = nemo_gyre_wind(lat, t_seconds)
    taum = jnp.sqrt(utau * utau + vtau * vtau)
    wndm = jnp.sqrt(taum / (1.22 * 1.5e-3))
    return GYRESurfaceBoundaryCondition(
        qsr.astype(jnp.float64),
        t_star.astype(jnp.float64),
        emp.astype(jnp.float64),
        utau.astype(jnp.float64),
        vtau.astype(jnp.float64),
        taum.astype(jnp.float64),
        wndm.astype(jnp.float64),
    )


def gyre_surface_forcings(card: NEMOTestcaseCard, state, kt):
    """Materialize the executed GYRE freshwater and surface forcing pair.

    ``kt`` may be a JAX scalar.  Keeping the seasonal clock in this shared
    function lets an outer ``lax.scan`` evaluate it from each step index
    inside the compiled day instead of freezing one day's forcing.
    """

    from legoesm.core.source_rounding import nemo_source_round
    from legoesm.ocean.eos import nemo_potential_temperature_from_conservative
    from legoesm.ocean.fidelity.nemo_recipe import nemo_gyre_qns
    from legoesm.ocean.freshwater import FreshwaterForcing
    from legoesm.ocean.state import OceanSurfaceForcing

    step = jnp.asarray(kt, dtype=jnp.float64)
    clock = nemo_source_round(
        step * jnp.asarray(card.dt_s, dtype=jnp.float64))
    sbc = gyre_surface_boundary_condition(card, clock)
    sst = state.T.data[..., 0]
    sst_m = nemo_potential_temperature_from_conservative(
        sst, state.S.data[..., 0])
    qns = nemo_gyre_qns(
        sst, sst_m, sbc.t_star_c, sbc.qsr_w_m2, sbc.emp_kg_m2_s)
    q_total = nemo_source_round(qns + sbc.qsr_w_m2)
    surface = OceanSurfaceForcing(
        sw_down=sbc.qsr_w_m2,
        q_net=q_total,
        tau_x=-(
            card.recipe.grid.cos_alpha_u[:, 1:] * sbc.utau_pa
            - card.recipe.grid.sin_alpha_u[:, 1:] * sbc.vtau_pa
        ),
        tau_y=-(
            card.recipe.grid.sin_alpha_u[:, 1:] * sbc.utau_pa
            + card.recipe.grid.cos_alpha_u[:, 1:] * sbc.vtau_pa
        ),
        tau_i_native=sbc.utau_pa,
        tau_j_native=sbc.vtau_pa,
    )
    zeros = jnp.zeros_like(sbc.emp_kg_m2_s)
    freshwater = FreshwaterForcing(
        precip=zeros,
        evap=sbc.emp_kg_m2_s,
        runoff=zeros,
        ice_fw=zeros,
        restoring=zeros,
    )
    return freshwater, surface


def _orca2_depth_ladder(e3t_1d: np.ndarray, e3w_1d: np.ndarray):
    """NEMO ``e3_to_depth`` scalar recurrence for the active ORCA2 levels.

    ``depth_e3.F90:109-130`` evaluates the two assignments in this order.  A
    vector cumulative sum is not substituted because its reduction tree is a
    different floating-point program.
    """

    nlev = int(e3t_1d.size)
    gdepw = np.empty(nlev, dtype=np.float64)
    gdept = np.empty(nlev, dtype=np.float64)
    gdepw[0] = 0.0
    gdept[0] = 0.5 * float(e3w_1d[0])
    for k in range(1, nlev):
        gdepw[k] = gdepw[k - 1] + float(e3t_1d[k - 1])
        gdept[k] = gdept[k - 1] + float(e3w_1d[k])
    return gdept, gdepw


def _orca2_masks(bottom_level: np.ndarray, strait_shlat: np.ndarray):
    """Reproduce ``dommsk`` masks on the de-haloed ORCA2 T-fold domain.

    The interior products are ``dommsk.F90:146-172``.  The no-slip extension
    is :207-217 with resolved ``rn_shlat=2`` and the domain-file strait
    override is :226-238.  The two final-row assignments are the de-haloed
    jperio=4 T-fold images that NEMO's ``lbc_lnk`` writes.
    """

    bottom = np.asarray(bottom_level, dtype=np.int32)
    nlat, nlon = bottom.shape
    nlev = int(bottom.max(initial=0))
    tmask = np.arange(nlev)[None, None, :] < bottom[..., None]
    umask = tmask & np.roll(tmask, -1, axis=1)
    vmask = tmask & np.roll(tmask, -1, axis=0)
    fmask_free = (
        tmask
        & np.roll(tmask, -1, axis=1)
        & np.roll(tmask, -1, axis=0)
        & np.roll(np.roll(tmask, -1, axis=0), -1, axis=1)
    )

    # T-fold boundary images on a de-haloed ORCA grid (Iperio=1, NFold=1,
    # NFtype=T).  The V row maps the penultimate native row with the T
    # permutation; the F row has the one-point stagger offset.
    perm_t = (nlon - np.arange(nlon)) % nlon
    vmask[-1] = vmask[-2, perm_t]

    # Resolved rn_shlat=2: replace zero free-slip F masks adjacent to any wet
    # U/V face.  Keep this as floating-point because NEMO deliberately emits
    # values 0, 0.5, 1 and 2 after the strait-file override.
    u_north = np.roll(umask, -1, axis=0)
    v_east = np.roll(vmask, -1, axis=1)
    adjacent = np.maximum.reduce((umask, u_north, vmask, v_east))
    fmask = np.where(fmask_free, 1.0, 2.0 * adjacent.astype(np.float64))
    shlat = np.asarray(strait_shlat, dtype=np.float64)
    fmask = np.where(shlat[..., None] >= 0.0, shlat[..., None], fmask)
    perm_f = (nlon - np.arange(nlon) - 1) % nlon
    fmask[-1] = fmask[-2, perm_f]
    return tmask, umask, vmask, fmask


# ORCA_R2 initial-condition hand alterations, transcribed from the compiled
# ``dtatsd.f90:218-253`` branch that this deck executes (``cn_cfg="ORCA"`` and
# ``nn_cfg=2`` come from the domain file's ``CfgName``/``CfgIndex``, and
# ``namelist_cfg`` sets ``ln_tsd_dmp = .true.``, so the branch is live).  NEMO
# applies them to the TIME-INTERPOLATED field before the land mask, and with
# ``ln_tint = .true.`` they are re-applied from the interpolated field at every
# call rather than accumulating.
#
# Index arithmetic, read off ``mppini.f90:1586-1594`` rather than inferred: the
# source writes global halo-frame indices ``ij0 = 101 + nn_hls`` and
# ``ii0 = 141 + nn_hls - 1``, and ``mi0``/``mj0`` map a global halo-frame index
# to ``index - nn_hls`` in the inner domain, so every ``nn_hls`` cancels and the
# boxes are the halo-independent inner one-based ranges below.  Level ranges are
# Fortran one-based inclusive.
_ORCA2_ALBORAN_BOX = (101, 109, 140, 154)      # (j0, j1, i0, i1), inner 1-based
_ORCA2_RED_SEA_BOX = (87, 96, 147, 159)
_ORCA2_ALBORAN_TEMPERATURE_OFFSETS_C = ((13, 13, -0.20), (14, 15, -0.35),
                                        (16, 25, -0.40))
_ORCA2_ALBORAN_SALINITY_OFFSETS_PSU = ((13, 13, -0.15), (14, 15, -0.25),
                                       (16, 17, -0.30), (18, 25, -0.35))
_ORCA2_RED_SEA_TEMPERATURES_C = ((4, 10, 7.0), (11, 13, 6.5), (14, 20, 6.0))


def build_orca2_ldf_dyn_coefficients(
    viscosity_path, tmask: np.ndarray, fmask: np.ndarray, *,
    halo_layout: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """NEMO ``ldf_dyn_init`` with ``nn_ahm_ijk_t = -30``: the coefficient is READ.

    The resolved ORCA2 run prints ``nn_ahm_ijk_t = -30``, so the compiled
    routine computes no coefficient at all.  It opens ``eddy_viscosity_3D.nc``
    and reads the whole three-dimensional field at T points and at F points
    (``ldfdyn.f90:348-353``), each read carrying its own grid-point nature and
    north-fold sign (``'T'`` and ``'F'``, both ``+1``); the read path completes
    the field with the ordinary lateral boundary exchange for that nature
    (``iom.f90:958-975``).  Because the resolved operator is the laplacian
    (``ln_dynldf_lap = T``), levels one to ``jpkm1`` are then multiplied by
    ``tmask``/``fmask`` and the last level is left alone -- no square root,
    which is the bilaplacian arm (``ldfdyn.f90:388-393``).

    ``rn_Uv`` and ``rn_Lv`` are read and printed and this arm never consults
    them: ``zah0`` (``ldfdyn.f90:314``) is not referenced inside the
    ``CASE( -30 )`` block.

    The north-fold exchange is NOT applied here.  On the shipped input file it
    is the identity over the owned domain for both natures, and that is a
    MEASURED, gated statement rather than an assumption: the round-9 gate
    refuses unless the file's last owned T row is its own mirrored left half
    (``lbcnfd.f90:584-638``) and its last owned F row is the row below at the
    reversed longitude (``lbcnfd.f90:722-746``).

    Parameters
    ----------
    viscosity_path : path to ``eddy_viscosity_3D.nc``.
    tmask, fmask : the card's own ``(n_lat, n_lon, nlev)`` masks.  With
        ``halo_layout`` they are the model-layout masks instead: ``tmask``
        ``(n_lat, n_lon, nlev)`` and ``fmask`` already on the vertex stagger
        ``(n_lat+1, n_lon+1, nlev)`` (e.g. the rn_shlat fmask).
    halo_layout : the model mesh is the file's inner domain plus one west
        cyclic halo column and a north fold row (the full eORCA1 332 x 362 vs
        the 331 x 360 file): T ``(j, i)`` = file ``(j, i-1)``, vertex
        ``(j, i)`` = file F ``(j-1, i-2)``, columns wrapping, the fold row a
        copy of the row below (the OMIP driver asserts the file is uniform
        there), the south vertex row a wall.

    Returns
    -------
    ahmt : (n_lat, n_lon, nlev)      T-point coefficient [m2/s].
    ahmf : (n_lat+1, n_lon+1, nlev)  F-point coefficient on legoESM's VERTEX
        layout, where ``vertex[j, i]`` is NEMO's F point ``(j-1, (i-1) mod
        n_lon)``; the south row has no NEMO source and is zero (a wall).
    """

    import netCDF4  # noqa: N813

    path = Path(viscosity_path)
    if not path.is_file():
        raise FileNotFoundError(f"missing ORCA2 eddy viscosity file: {path}")
    nlev = tmask.shape[-1]
    with netCDF4.Dataset(path, "r") as ds:
        ds.set_auto_maskandscale(False)
        raw_t = np.asarray(ds.variables["ahmt_3d"][0], dtype=np.float64)
        raw_f = np.asarray(ds.variables["ahmf_3d"][0], dtype=np.float64)
    # File axes are (z, y, x); the card's are (y, x, z).
    if halo_layout:
        t = np.moveaxis(raw_t, 0, -1)[..., :nlev]
        f = np.moveaxis(raw_f, 0, -1)[..., :nlev]
        n_lon = tmask.shape[1]
        t = t[:, (np.arange(n_lon) - 1) % t.shape[1]]
        f = f[:, (np.arange(n_lon + 1) - 2) % f.shape[1]]
        t = np.concatenate([t, t[-1:]], axis=0)
        f = np.concatenate([np.zeros((1,) + f.shape[1:]), f, f[-1:]], axis=0)
        return t * tmask, f * fmask
    ahmt = np.moveaxis(raw_t, 0, -1)[..., :nlev] * tmask
    ahmf_native = np.moveaxis(raw_f, 0, -1)[..., :nlev] * fmask
    n_lat, n_lon = ahmf_native.shape[0], ahmf_native.shape[1]
    ahmf = np.zeros((n_lat + 1, n_lon + 1, nlev), dtype=np.float64)
    columns = (np.arange(n_lon + 1) - 1) % n_lon
    ahmf[1:] = ahmf_native[:, columns]
    return ahmt, ahmf


def _orca2_box(field, box):
    """Inner one-based ``(j0, j1, i0, i1)`` box as a mutable view."""

    j0, j1, i0, i1 = box
    return field[j0 - 1:j1, i0 - 1:i1]


def apply_orca2_hand_alterations(temperature, salinity):
    """Apply the ORCA_R2 initial hand alterations IN PLACE, in source order.

    ``temperature`` and ``salinity`` are the time-interpolated, UNMASKED input
    fields shaped ``(nlat, nlon, nlev)``.  NEMO subtracts the Alboran Sea
    temperature then salinity increments and finally assigns the Red Sea deep
    temperatures, all before the land mask (``dtatsd.f90:218-253``, masked at
    ``:307-310``).
    """

    alboran_t = _orca2_box(temperature, _ORCA2_ALBORAN_BOX)
    for k0, k1, offset in _ORCA2_ALBORAN_TEMPERATURE_OFFSETS_C:
        alboran_t[..., k0 - 1:k1] += np.float64(offset)
    alboran_s = _orca2_box(salinity, _ORCA2_ALBORAN_BOX)
    for k0, k1, offset in _ORCA2_ALBORAN_SALINITY_OFFSETS_PSU:
        alboran_s[..., k0 - 1:k1] += np.float64(offset)
    red_sea_t = _orca2_box(temperature, _ORCA2_RED_SEA_BOX)
    for k0, k1, value in _ORCA2_RED_SEA_TEMPERATURES_C:
        red_sea_t[..., k0 - 1:k1] = np.float64(value)


_ORCA2_MONTH_CENTRES_DAY = np.asarray(
    (15.5, 45.0, 74.5, 105.0, 135.5, 166.0,
     196.5, 227.5, 258.0, 288.5, 319.0, 349.5),
    dtype=np.float64,
)
_ORCA2_YEAR_DAYS = np.float64(365.0)
_ORCA2_SECONDS_PER_DAY = np.float64(86400.0)


def build_orca2_ts_at_step(
    temperature_path,
    salinity_path,
    tmask,
    *,
    kt: int, dt_s: float,
    apply_hand_alterations: bool = True,
    mask_evaluation: str = "where_zero",
):
    """ORCA2's time-interpolated T/S climatology for one NEMO step.

    The executed order is the compiled one: select the two monthly records, do
    ``fldread``'s two-record time interpolation, apply the ORCA_R2 hand
    alterations (``dtatsd.f90:218-253``), then mask.  The z/zps branch
    (``dtatsd.f90:307-310``) masks AFTER the copy, which is why the alterations
    are applied to the unmasked field.

    ``apply_hand_alterations=False`` is an ABLATION CONTROL for the fidelity
    gate -- it reproduces the pre-transcription state so the gate can show the
    alterations own the whole residual.  It is not a configuration knob and no
    card, recipe or driver exposes it; the card always takes the default, which
    is what NEMO executes.
    """

    if isinstance(kt, bool) or not isinstance(kt, (int, np.integer)) or kt < 1:
        raise ValueError(f"kt must be a positive integer, got {kt!r}")
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")

    from legoesm.ocean.forcing.nemo_fld_read import read_netcdf_variable_cached

    # fldread.f90:200-246 uses the half-step date of the current call.  The
    # no-leap ORCA2 records are centred in each calendar month; extend the
    # December/January pair across the cyclic yearly seam.
    elapsed_day = np.float64((np.float64(kt) - np.float64(0.5))
                             * np.float64(dt_s) / _ORCA2_SECONDS_PER_DAY)
    year_day = np.float64(elapsed_day % _ORCA2_YEAR_DAYS)
    after_slot = int(np.searchsorted(
        _ORCA2_MONTH_CENTRES_DAY, year_day, side="right"))
    if after_slot == 0:
        before_index, after_index = 11, 0
        before_day, after_day = np.float64(-15.5), np.float64(15.5)
    elif after_slot == 12:
        before_index, after_index = 11, 0
        before_day, after_day = np.float64(349.5), np.float64(380.5)
    else:
        before_index, after_index = after_slot - 1, after_slot
        before_day = _ORCA2_MONTH_CENTRES_DAY[before_index]
        after_day = _ORCA2_MONTH_CENTRES_DAY[after_index]
    after_weight = np.float64(
        (year_day - before_day) / (after_day - before_day))
    before_weight = np.float64(1.0) - after_weight
    variables = {
        "votemper": read_netcdf_variable_cached(
            temperature_path, "votemper", auto_maskandscale=True),
        "vosaline": read_netcdf_variable_cached(
            salinity_path, "vosaline", auto_maskandscale=True),
    }
    t_before = variables["votemper"][before_index, :30]
    t_after = variables["votemper"][after_index, :30]
    s_before = variables["vosaline"][before_index, :30]
    s_after = variables["vosaline"][after_index, :30]
    temperature = np.moveaxis(
        before_weight * t_before + after_weight * t_after, 0, -1)
    salinity = np.moveaxis(
        before_weight * s_before + after_weight * s_after, 0, -1)

    if apply_hand_alterations:
        apply_orca2_hand_alterations(temperature, salinity)

    if mask_evaluation == "nemo_tmask_multiply":
        # dtatsd.f90:306-311 multiplies ptsd(:,:,:,jp_tem/jp_sal) by REAL(wp)
        # tmask(:,:,:), leaving IEEE-754 -0.0 where raw interpolated
        # temperature is negative on dry cells.
        mask_f64 = np.asarray(tmask, dtype=np.float64)
        return (temperature * mask_f64, salinity * mask_f64)
    if mask_evaluation != "where_zero":
        raise ValueError(
            f"unknown ORCA2 T/S mask_evaluation={mask_evaluation!r}; "
            "expected 'where_zero' or 'nemo_tmask_multiply'"
        )
    return (np.where(tmask, temperature, 0.0), np.where(tmask, salinity, 0.0))


class ORCA2InitialIce(NamedTuple):
    """SI3 ``&namini`` analytic initial ice, each pair (north, south).

    ``pond_concentration`` is the pond area per cell (NEMO's zapnd_ini =
    rn_apd_ini * a_i, iceistate.F90:324,335; zero when ln_pnd = F, :343-346).
    """

    thres_sst: float
    ice_concentration: tuple[float, float]
    ice_thickness_m: tuple[float, float]
    snow_thickness_m: tuple[float, float]
    pond_concentration: tuple[float, float]
    pond_depth_m: tuple[float, float]


# The ORCA2 deck's five-category, ponds-on initial ice (a_p = .2*a_i, h_p = .05 m).
ORCA2_DECK_INITIAL_ICE = ORCA2InitialIce(
    thres_sst=2.0,
    ice_concentration=(0.9, 0.9),
    ice_thickness_m=(2.0, 1.0),
    snow_thickness_m=(0.2, 0.2),
    pond_concentration=(0.18, 0.18),
    pond_depth_m=(0.05, 0.05),
)


def orca2_initial_ice_ssh(
    temperature, salinity, tmask, f_t, e1e2t, ice: ORCA2InitialIce, *, ln_teos10: bool
) -> np.ndarray:
    """Initial SSH after SI3's levitating initial snow+ice+pond mass.

    iceistate.F90:262-291 creates one-category ice from the surface T/S and
    hemisphere, :309-393 distributes it over jpl categories while conserving
    volume, and :398-427 removes the globally averaged snow+ice+pond mass
    from SSH.
    """

    surface_s = salinity[..., 0]
    surface_t = temperature[..., 0]
    from legoesm.ocean.eos import nemo_eos_fzp_eos80
    from legoesm.core.seawater_freezing import nemo_eos_fzp

    freezing_t = np.asarray(
        nemo_eos_fzp(surface_s) if ln_teos10 else nemo_eos_fzp_eos80(surface_s)
    )
    surface_wet = tmask[..., 0]
    initial_ice = (((surface_t - freezing_t) * surface_wet < ice.thres_sst)
                   & surface_wet)
    north = f_t >= 0.0

    def hemisphere(pair):
        return np.where(north, pair[0], pair[1])

    snow_ice_pond_mass = np.where(
        initial_ice,
        hemisphere(ice.ice_concentration) * (
            constants.rho_snow * hemisphere(ice.snow_thickness_m)
            + constants.rho_ice * hemisphere(ice.ice_thickness_m))
        + constants.rho_water * hemisphere(ice.pond_concentration)
        * hemisphere(ice.pond_depth_m),
        0.0,
    )
    # dom_uniq (domutl.F90:91-121) excludes the duplicated right half of the
    # T-fold row from glob_2Dsum.  On this de-haloed T-fold, the retained
    # half is i < n_lon/2.  With the deck ice the exact reduction below
    # reproduces the source-produced -0.09343505872684969 m adjustment.
    unique_t = np.ones(surface_wet.shape, dtype=np.float64)
    unique_t[-1, surface_wet.shape[1] // 2 :] = 0.0
    ssh_adjustment = np.sum(
        snow_ice_pond_mass / NEMO_CONSTANTS_CONFIG.rho_0 * e1e2t * unique_t
    ) / np.sum(e1e2t * surface_wet * unique_t)
    return np.where(surface_wet, -ssh_adjustment, 0.0)


def build_orca2_initial_ts(
    temperature_path,
    salinity_path,
    tmask,
    *,
    apply_hand_alterations: bool = True,
    mask_evaluation: str = "where_zero",
):
    """ORCA2's kt=1 independent initial T/S, retained as the stable API."""

    return build_orca2_ts_at_step(
        temperature_path, salinity_path, tmask,
        kt=1, dt_s=10800.0,
        apply_hand_alterations=apply_hand_alterations,
        mask_evaluation=mask_evaluation,
    )


def build_orca2_istate_for_mode(
    temperature_path,
    salinity_path,
    tmask,
    *,
    f_t,
    e1e2t,
    initial_state: str,
    ln_teos10: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ORCA2 initial ``(T, S, ssh)`` for an explicit card ``initial_state`` mode.

    ``initial_state`` has no default:
    * ``"si3_iceistate"`` retains the certified ORCA2+SI3 card's ``where_zero``
      tracer mask and SI3 ``ice_istate`` levitating-ice sea-level depression
      (``iceistate.F90:398-427``).
    * ``"nemo_k0_istate"`` reproduces NEMO K0 (``nn_ice = 1``): ``dta_tsd``
      masks ``T`` and ``S`` by ``REAL(wp)`` ``tmask`` multiplication
      (``istate.f90:118``, ``dtatsd.f90:306-311``), and ``sbc_init`` skips
      ``ice_init``/``ice_istate`` so ``ssh`` starts at ``0._wp``
      (``sbcmod.f90:376-384``, ``restart.f90:398,405,408``).
    """

    if initial_state == "si3_iceistate":
        t_init, s_init = build_orca2_initial_ts(
            temperature_path, salinity_path, tmask,
            mask_evaluation="where_zero",
        )
        initial_ssh = orca2_initial_ice_ssh(
            t_init, s_init, tmask, f_t, e1e2t, ORCA2_DECK_INITIAL_ICE,
            ln_teos10=ln_teos10,
        )
        return t_init, s_init, initial_ssh
    if initial_state == "nemo_k0_istate":
        t_init, s_init = build_orca2_initial_ts(
            temperature_path, salinity_path, tmask,
            mask_evaluation="nemo_tmask_multiply",
        )
        initial_ssh = np.zeros(np.asarray(tmask).shape[:2], dtype=np.float64)
        return t_init, s_init, initial_ssh
    raise ValueError(
        f"unknown ORCA2 initial_state={initial_state!r}; "
        "expected 'si3_iceistate' or 'nemo_k0_istate'"
    )


_ORCA2_RESTO_SHA256 = (
    "f4b6aec4695f984eab3a3ad9f2efdcf80d19180cf5f55aa4a93e3f45639b8634")


def build_orca2_damping_for_step(
    deck_root: str | Path,
    tmask,
    *,
    kt: int,
    dt_s: float,
    mask_evaluation: str = "where_zero",
) -> SpongeForcing:
    """Build ORCA2 ``tra_dmp`` inputs from the SHA-pinned local products."""

    from legoesm.ocean.forcing.nemo_fld_read import read_netcdf_variable_cached

    root = Path(deck_root)
    resto_path = root / "resto.nc"
    if not resto_path.is_file():
        raise FileNotFoundError(f"missing ORCA2 damping file: {resto_path}")
    if hashlib.sha256(resto_path.read_bytes()).hexdigest() != _ORCA2_RESTO_SHA256:
        raise ValueError(f"ORCA2 damping file has wrong SHA-256: {resto_path}")
    raw = read_netcdf_variable_cached(
        resto_path, "resto", auto_maskandscale=False,
    )[:30]
    rate = np.moveaxis(raw, 0, -1)
    if rate.shape != np.asarray(tmask).shape:
        raise ValueError(
            f"resto shape {rate.shape!r} != tracer mask {np.asarray(tmask).shape!r}")
    temperature, salinity = build_orca2_ts_at_step(
        root / "data_1m_potential_temperature_nomask.nc",
        root / "data_1m_salinity_nomask.nc",
        tmask, kt=kt, dt_s=dt_s, apply_hand_alterations=True,
        mask_evaluation=mask_evaluation,
    )
    return SpongeForcing(
        gamma=jnp.asarray(rate, dtype=jnp.float64),
        T_ref=jnp.asarray(temperature, dtype=jnp.float64),
        S_ref=jnp.asarray(salinity, dtype=jnp.float64),
        nemo_kt=int(kt),
    )


# --- ORCA2 internal-wave mixing (NEMO zdfiwm; de Lavergne et al. 2020) ---
# zdf_iwm_init replaces the namelist backgrounds once the wave arm is on:
# the momentum background becomes the molecular viscosity and the tracer
# background a very small diffusive minimum, because the wave field is now
# what sets the interior background.
_ORCA2_IWM_AVMB = 1.4e-6   # NEMO rnu [m2/s]
_ORCA2_IWM_AVTB = 1.0e-10  # [m2/s]


def _orca2_iwm_forcing(path, surface_tmask: np.ndarray, lat_t, lon_t):
    """The six wave-power / decay-scale maps, as zdf_iwm_init reads them.

    Delegates to the shared loader, which masks the four power maps with the
    surface tracer mask (NEMO's ``smask0``), leaves the decay scales unmasked,
    guards a non-positive critical-slope scale before inverting it, and stores
    that inverse, which is what the scheme consumes.  The ORCA2 product is on
    this card's own grid, so the loader's coordinate check takes its
    pass-through branch and nothing is regridded; the assertion below is what
    makes that a checked fact rather than an assumption.
    """
    from legoesm.ocean.forcing.curvilinear_regrid import coords_match
    from legoesm.ocean.iwm_forcing import load_iwm_forcing, read_iwm_file

    raw = read_iwm_file(str(path))
    if not coords_match(raw["nav_lat"], raw["nav_lon"],
                        np.asarray(lat_t, dtype=np.float64),
                        np.asarray(lon_t, dtype=np.float64),
                        tol_deg=1.0e-3):
        raise ValueError(
            "the ORCA2 internal-wave product is not on this card's grid; "
            "this card reads it directly and never regrids it")
    return load_iwm_forcing(
        str(path), lat_t, lon_t,
        land_mask=np.asarray(surface_tmask, dtype=np.float64),
        coord_match_tol_deg=1.0e-3,
    )


def build_orca2_zps_card(
    deck_root: str | Path,
    *,
    initial_state: str = "si3_iceistate",
) -> NEMOTestcaseCard:
    """Build the source-file-driven ORCA2+SI3 card through ocean kt=1 entry.

    This constructor intentionally requires the external deck path.  It reads
    NEMO's own domain and initial-condition files; it never synthesizes a
    nominal two-degree grid.  Selected mechanisms not yet supported by the
    shared WS-RK3 program remain named in ``unmeasured_features`` and make the
    Phase-2 gate stop before their first consumer.
    """

    try:
        import netCDF4  # noqa: N813
    except ImportError as exc:
        raise ImportError("netCDF4 is required to build the ORCA2 card") from exc

    root = Path(deck_root)
    domain_path = root / "ORCA_R2_zps_domcfg.nc"
    temperature_path = root / "data_1m_potential_temperature_nomask.nc"
    salinity_path = root / "data_1m_salinity_nomask.nc"
    # ldfdyn.f90:348-353 opens this exact file name in the run directory; the
    # record's directory symlinks it to the deck, so the deck root is where it
    # is read from here.
    viscosity_path = root / "eddy_viscosity_3D.nc"
    # namelist_cfg's namzdf_iwm names this root for all six wave-power and
    # decay-scale fields, and the run log shows it opened six times.
    iwm_path = root / "zdfiwm_forcing_orca2.nc"
    required = (domain_path, temperature_path, salinity_path, viscosity_path,
                iwm_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing ORCA2 deck files: {missing}")

    with netCDF4.Dataset(domain_path, "r") as ds:
        e3t_1d = np.asarray(ds.variables["e3t_1d"][:30], dtype=np.float64)
        e3w_1d = np.asarray(ds.variables["e3w_1d"][:30], dtype=np.float64)
        # Level jpk is NEMO's masked dummy bottom; zdftke's bottom-up
        # mixing-length scan reads its thickness (zdftke.f90:690-692).
        e3t_jpk = np.asarray(ds.variables["e3t_0"][30], dtype=np.float64)
        bottom = np.asarray(ds.variables["bottom_level"][:], dtype=np.int32)
        strait = np.asarray(ds.variables["strait_shlat"][:], dtype=np.float64)
        raw_e3 = {
            name: np.moveaxis(
                np.asarray(ds.variables[name][:30], dtype=np.float64), 0, -1
            )
            for name in ("e3t_0", "e3u_0", "e3v_0", "e3f_0")
        }
        metric = {
            name: np.asarray(ds.variables[name][:], dtype=np.float64)
            for name in (
                "e1t", "e2t", "e1u", "e2u", "e1v", "e2v", "e1f", "e2f",
                "ff_f", "gphit", "glamt",
            )
        }

    grid = create_tripole_grid(
        domain_path,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        omega=float(NEMO_CONSTANTS_CONFIG.Omega),
        dtype=jnp.float64,
        min_dx_m=0.0,
        fold_convention="(n_lon-i)%n_lon",
        # ORCA2's domain file supplies ff_t and ff_f, so NEMO reads them
        # instead of recomputing 2*Omega*sin(lat) (domhgr.F90:222-227).  This
        # card is the NEMO-literal one, so it opts in; every other tripole
        # caller keeps the analytic default.
        use_mesh_coriolis=True,
    )._replace(  # htau reads native gphit, zdftke.f90:864
        native_lat_T_deg=jnp.asarray(metric["gphit"], dtype=jnp.float64))
    tmask, umask, vmask, fmask = _orca2_masks(bottom, strait)
    # dommsk.F90:146-198 copies the four-T-cell free-slip mask into
    # fe3mask before rn_shlat and strait_shlat alter the vorticity fmask.
    fe3mask = np.asarray(
        nemo_fe3mask_from_tmask(tmask.astype(np.float64), grid=grid),
        dtype=np.float64,
    )
    gdept, gdepw = _orca2_depth_ladder(e3t_1d, e3w_1d)
    h_partial = raw_e3["e3t_0"] * tmask
    bathymetry = np.sum(h_partial, axis=-1)
    hu = np.sum(raw_e3["e3u_0"] * umask, axis=-1)
    hv = np.sum(raw_e3["e3v_0"] * vmask, axis=-1)
    # domain.F90:149-152 uses V masks on the F-column depth, not fmask.
    hf = np.sum(
        raw_e3["e3f_0"] * vmask * np.roll(vmask, -1, axis=1), axis=-1
    )
    hf[-1] = hf[-2, (grid.n_lon - np.arange(grid.n_lon) - 1) % grid.n_lon]
    operands = NemoEENBarotropicOperands(
        ff_f=metric["ff_f"],
        e3u_0=raw_e3["e3u_0"],
        e3v_0=raw_e3["e3v_0"],
        e3f_0=raw_e3["e3f_0"],
        umask=umask.astype(np.float64),
        vmask=vmask.astype(np.float64),
        fmask=fmask,
        fe3mask=fe3mask,
        hu_0=hu,
        hv_0=hv,
        hf_0=hf,
        e1t=metric["e1t"],
        e2t=metric["e2t"],
        e1u=metric["e1u"],
        e2u=metric["e2u"],
        e1v=metric["e1v"],
        e2v=metric["e2v"],
        e1f=metric["e1f"],
        e2f=metric["e2f"],
    )
    z_ref = create_z_star_from_thicknesses(
        e3t_1d,
        t_depth_ref_m=gdept,
        nemo_gdept_0_m=np.broadcast_to(gdept, h_partial.shape),
        nemo_gdepw_0_m=np.broadcast_to(gdepw, h_partial.shape),
        nemo_e3t_0_m=raw_e3["e3t_0"],
        # Under key_vco_1d3d, domzgr_substitute.h90:71-101 keeps e3w on its
        # 1-D reference ladder while T/U/V/F thicknesses are 3-D.
        nemo_e3w_0_m=np.broadcast_to(e3w_1d, h_partial.shape),
        nemo_hu_0_m=hu,
        nemo_hv_0_m=hv,
        nemo_e1e2t_m=metric["e1t"] * metric["e2t"],
        nemo_e1e2u_m=metric["e1u"] * metric["e2u"],
        nemo_e1e2v_m=metric["e1v"] * metric["e2v"],
        nemo_e2u_m=metric["e2u"],
        nemo_e1v_m=metric["e1v"],
        nemo_een_barotropic_m=operands,
    )
    ahmt, ahmf = build_orca2_ldf_dyn_coefficients(
        viscosity_path, tmask.astype(np.float64), fmask)
    z_coord = create_partial_cell_coordinate(
        z_ref, bathymetry, bottom_index_rule="nemo_tpoint"
    )._replace(
        nemo_ldf_ahmt=jnp.asarray(ahmt, dtype=jnp.float64),
        nemo_ldf_ahmf=jnp.asarray(ahmf, dtype=jnp.float64),
        h_partial=jnp.asarray(h_partial, dtype=jnp.float64),
        bottom_level=jnp.asarray(bottom - 1, dtype=jnp.int32),
        is_active=jnp.asarray(tmask),
        nemo_e3t_0=jnp.asarray(raw_e3["e3t_0"], dtype=jnp.float64),
        nemo_bbl_e3u_0=jnp.asarray(raw_e3["e3u_0"], dtype=jnp.float64),
        nemo_bbl_e3v_0=jnp.asarray(raw_e3["e3v_0"], dtype=jnp.float64),
        nemo_e3t_jpk=jnp.asarray(e3t_jpk, dtype=jnp.float64),
    )

    model_config = _model_config(
        barotropic_time_filter="nemo_ab3am4",
        nemo_barotropic_filter_alpha=0.09,
        n_barotropic_substeps=65,
        bbl_adv_option=0,
        bbl_gamma_s=0.0,
        bbl_diffusive_option=1,
        bbl_aht_m2_s=1000.0,
        whole_step_identity="orca2_vector_een_c2",
        # ln_lc: the literal Langmuir source, imlc = mbkt+1 when no level
        # crosses (zdftke.f90:311-378, :354; Decision 135, round 312).
        tke_langmuir_evaluation="nemo_literal",
    )
    if model_config.eos == "nemo_teos10":
        freezing_ln_teos10 = True
    elif model_config.eos == "nemo_eos80":
        freezing_ln_teos10 = False
    else:
        raise ValueError(
            "ORCA2 initial freezing point requires a NEMO TEOS-10 or EOS-80 "
            f"model_config.eos, got {model_config.eos!r}"
        )

    if initial_state == "si3_iceistate":
        temperature, salinity = build_orca2_initial_ts(
            temperature_path, salinity_path, tmask)

        initial_ssh = orca2_initial_ice_ssh(
            temperature, salinity, tmask, np.asarray(grid.f_T),
            metric["e1t"] * metric["e2t"], ORCA2_DECK_INITIAL_ICE,
            ln_teos10=freezing_ln_teos10)
    else:
        temperature, salinity, initial_ssh = build_orca2_istate_for_mode(
            temperature_path,
            salinity_path,
            tmask,
            f_t=np.asarray(grid.f_T),
            e1e2t=metric["e1t"] * metric["e2t"],
            initial_state=initial_state,
            ln_teos10=freezing_ln_teos10,
        )

    state = rest_state_latlon_cgrid_ocean(
        grid,
        z_coord,
        T_water_init_C=0.0,
        T_deep=0.0,
        S_uniform=0.0,
        H_max=float(np.max(bathymetry)),
        land_mask_override=tmask[..., 0],
        H_bathy_override=bathymetry,
        nemo_prognostic_barotropic_velocity=True,
    )
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(temperature, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.asarray(salinity, dtype=jnp.float64)),
        eta=state.eta.replace(data=jnp.asarray(initial_ssh, dtype=jnp.float64)),
    )

    # Geometry-ladder G1 rounds 2-3: ORCA2's T-pivot fold retains NEMO's
    # fold-image V transport in vor_een and in the split-explicit live face
    # depth. These are deck-invariant geometry statements, so every hierarchy
    # and OMT card derived from this ORCA2 identity carries them explicitly.
    model_config = model_config._replace(
        een_fold_image_v_row=True,
        rk3_stage1_ssh_nemo_literal=True,
        # ORCA2 retains the pre-catch-up routes.  Its RGB shortwave makes the
        # Kmm selector inert, but the card still states it explicitly.
        nemo_qsr_stage3_kmm_source_association=False,
        vmix_eos_use_config_rho0=False,
        barotropic=model_config.barotropic._replace(
            barotropic_fold_top_v_face_ssh=True,
            barotropic_substep_dt_nemo_literal=True,
        ),
    )
    # Decision 122 (ORCA2 round 278): geometry-ladder-certified statements
    # whose cited line the ORCA2 build executes, each meeting no-exact-loss and
    # first-over-bar-not-away on rung 0, OMT-1..4 and rung 10 (both labels).
    # Left off: the completed-stage top-V fold exchange (held, Decision 125:
    # rung-0 ten-step SSH maximum 0.38 -> 8.39 m).
    model_config = model_config._replace(
        # G1b round 2 / ORCA2 round 282: np_CRV divides its relative
        # circulation by NEMO's F-cell area e1f*e2f (vor_een,
        # dynvor.f90:762-766;
        # domhgr.f90:156), not the grid library's generic vertex area.
        # The companion vector-form fold unit stays off: it reaches the live
        # W-thickness guard at kt=8 on rung 0 / OMT-4 and on the shipped card
        # under both labels.
        een_nemo_relative_vorticity=True,
        zdf_momentum_nemo_face_thickness=True,
        zdf_momentum_stage_r3u_nemo_literal=True,
        zdf_tracer_nemo_rounded_thickness=True,
        barotropic_rhs_ascending_level_sum=True,
        rk3_stage1_rhs_nemo_literal=True,
        rk3_stage_velocity_written_order=True,
        zdf_barotropic_removal_nemo_literal=True,
        rk3_stage_r3f_nemo_literal=True,
        rk3_stage_r3t_nemo_literal=True,
        nemo_eos_gdept_rounded_product=True,
        rk3_stage_r3uv_nemo_literal=True,
        # G4 rounds 6-9: the shipped ORCA2 forcing/tracer program executes
        # NEMO's stored wind divisor, folded V stress, live stress divisor,
        # written tracer updates, and stored stage-3 Kmm thickness.
        barotropic_wind_nemo_stored_depth=True,
        surface_stress_nemo_fold_vector_sign=True,
        zdf_surface_stress_nemo_face_thickness=True,
        rk3_stage_tracer_written_order=True,
        rk3_stage3_heat_nemo_written=True,
        rk3_stage3_tracer_nemo_stored_thickness=True,
        # G5 round 4 / ORCA2 round 304: stage-1/2 stored Kmm divisor and EMP
        # dilution (trasbc.f90:284-286; r3t(Kaa) stprk3_stg.f90:177) and the
        # stage-3 recorded-sfx salt Krhs (trasbc.f90:308).
        rk3_stage2_tracer_nemo_stored_thickness=True,
        rk3_stage3_salt_nemo_written=True,
        # Decision 133 / round 305: G7's bottom residual and dyn_zdf bottom
        # RHS on the ln_lin bundle applied below.  G5's ice-ocean top drag
        # stays off until the card computes rCdU_ice itself.
        nemo_bottom_drag_written_statements=True,
        # G6 rounds 1-8 / ORCA2 round 308 (Decision 122): the vector Krhs
        # order HPG -> VOR -> KEG with the KEG product rounded
        # (stp2d.f90:141/:147/:164), vor_een's written order and np_CRV's
        # top-F U fold halo (dynvor.f90:762-766), and the momentum wzv/zad
        # forms: stored r3 ratios (sshwzv.f90:297-298), the stage-2 clock
        # pair rn_Dt/2 with r3t(Kaa) = r1_2*(r3t(Kbb)+r3ta) and the stored
        # Kmm ratios (stprk3_stg.f90:188-189, :221, :327), dyn_zad's written
        # association (dynzad.f90:112-126).  Lines: ORCA2_OMIP_L4 ppsrc.
        # Left off: G6's fold statements (raw pivot V mask, fold unit, HPG
        # fold geometry, top-V exchange); they need the stage-1 transport
        # V mask (stprk3_stg.f90:283), which no rung certifies.
        rk3_vector_rhs_nemo_order=True,
        een_vorticity_written_order=True,
        een_nemo_top_f_u_halo=True,
        nemo_wzv_stored_r3_ratios=True,
        nemo_zad_written_association=True,
        nemo_stage2_momentum_wzv_half_step=True,
        nemo_stage_momentum_wzv_stored_kmm_ratios=True,
        # G8 round 1 / ORCA2 round 310 (Decision 122): dyn_ldf_lev's curl
        # term reads the stored r1_e1e2f (domhgr.f90:156 -> dynldf_lev.f90:123)
        # and stage 3 reads r3f = r1_2*(r3fb + r3fa) (stprk3_stg.f90:245).
        # Round 311: stp_2D's stage-1 order hpg -> ldf -> vor -> keg
        # (stp2d.f90:141/:144/:147/:164), G1b's dyn_keg guard kept.
        nemo_ldf_stored_f_area=True,
        nemo_ldf_stage_r3f=True,
        rk3_stage1_ldf_source_order=True,
        # ORCA2 round 318 (Decision 122, Decisions 125/137 re-measured): the
        # north-fold set, which passes only as a whole.  G9 (gridladder round
        # 52): stage transport V mask after its fold exchange and the vn_adv/
        # r3v exchanges (stprk3_stg.f90:283, dommsk.f90:232, dynspg_ts.f90:844,
        # stprk3_stg.f90:169), FCT fold images (traadv_fct.f90:311), the
        # end-of-stage pivot fold (stprk3_stg.f90:795-796), the stage wzv
        # clock pair, stored tracer-wzv r3t and stored r3u/r3v (stprk3_stg.f90
        # :177-179, :221-223, :282-283); G6's raw pivot V mask, vector fold
        # unit and top-V exchange; G8's fold rows.  G9's stage-3 Krhs order
        # stays off: its path refuses the diffusive BBL and needs the forced
        # stage-3 heat/salt forms.
        rk3_stage_transport_raw_vmask=True,
        rk3_stage_transport_fold_exchanges=True,
        fct_fold_exchange=True,
        rk3_end_of_stage_pivot_fold=True,
        rk3_stage_wzv_nemo_clock_pair=True,
        rk3_stage_tracer_wzv_stored_kmm_ratios=True,
        rk3_stage_transport_stored_r3uv=True,
        rk3_vector_raw_vmask=True,
        rk3_fold_exchange_top_v_row=True,
        nemo_ldf_fold_rows=True,
        barotropic=model_config.barotropic._replace(
            barotropic_een_ratio_fold_exchange=True,
            barotropic_een_fe3mask_pivot_row=True,
            barotropic_een_ratio_written_order=True,
            barotropic_literal_fold_unit_vector_form=True,
        ),
    )
    # Decision 132 via Decision 122 (round 308): the first vector-form wzv
    # (stp2d.f90:152/:156) reads NEMO's carried slot ssh(Naa) =
    # 2*ssh(Nbb) - ssh(Naa) (stprk3.f90:237 in ORCA2_OMIP_L4).
    model_config = with_first_wzv_after_ssh(
        model_config, "rk3_extrapolated_carried")
    # Decision 133: namelist_cfg's &namdrg ln_lin = T with ln_drgimp = T
    # replaces the quadratic law inherited from the GYRE base.
    model_config = _nemo_linear_bottom_drag(model_config)
    # V3 round 13 / ORCA2 round 309 (Decision 122): zdf_evd's trigger
    # MIN(rn2, rn2b) <= -1e-12 (zdfevd.f90:108-109) reads the step-entry bn2
    # on Nbb (stprk3.f90:171/174), not N2 rebuilt on the stage-3 sea level.
    _ph = model_config.physics
    model_config = model_config._replace(physics=_ph._replace(
        convection=_ph.convection._replace(
            enhanced_diffusion=_ph.convection.enhanced_diffusion._replace(
                trigger_step_entry_bn2=True))))
    # zdfphy.F90:146-173 initializes the pre-closure coefficient memory
    # before zdf_tke_init.  This deck resolves nn_avb=0, nn_havtb=1, so avm_k
    # is constant rn_avm0=1.2e-4 while avt_k is rn_avt0=1.2e-5 times the
    # three literal latitude-band WHERE statements (:160-168).  Then
    # zdftke.F90:839-846 sees ln_zdfiwm=T and forces rn_emin=1e-10 before
    # tke_rst initializes en (:914-923).  Seed those carried card inputs here;
    # the shared step consumes the same state fields.
    lat_t = metric["gphit"]
    avtb_2d = np.ones(lat_t.shape, dtype=np.float64)
    select = (-15.0 <= lat_t) & (lat_t < -5.0)
    avtb_2d[select] = 1.0 - 0.09 * (lat_t[select] + 15.0)
    select = (-5.0 <= lat_t) & (lat_t < 5.0)
    avtb_2d[select] = 0.1
    select = (5.0 <= lat_t) & (lat_t < 15.0)
    avtb_2d[select] = 0.1 + 0.09 * (lat_t[select] - 5.0)
    wet_w = tmask[..., 1:30]
    avm_pre = np.float64(1.2e-4) * wet_w
    avt_pre = (avtb_2d[..., None] * np.float64(1.2e-5)) * wet_w
    en_pre = np.float64(1.0e-10) * wet_w
    dissl_pre = np.float64(1.0e-12) * wet_w
    state = state._replace(
        tke=Field(data=jnp.asarray(en_pre), name="tke",
                  dims=("lat", "lon", "level"), units="m^2/s^2"),
        tke_avm=Field(data=jnp.asarray(avm_pre), name="tke_avm",
                      dims=("lat", "lon", "level"), units="m^2/s"),
        tke_avt=Field(data=jnp.asarray(avt_pre), name="tke_avt",
                      dims=("lat", "lon", "level"), units="m^2/s"),
        tke_avm_surface=Field(
            data=jnp.asarray(np.float64(1.2e-4) * tmask[..., 0]),
            name="tke_avm_surface", dims=("lat", "lon"), units="m^2/s"),
        tke_dissl=Field(data=jnp.asarray(dissl_pre), name="tke_dissl",
                        dims=("lat", "lon", "level"), units="s^-1"),
    )
    tke_config = model_config.physics.vertical_mixing.tke._replace(
        tke_background=1.0e-10,
        # ORCA2 namelist_cfg:396 sets ln_zdfiwm=.TRUE., so zdf_tke_init takes
        # the FORCED arm: rn_emin=1e-10 AND rmxl_min=1e-3 (zdftke.F90:841-843).
        # The derived ln_zdfiwm=.FALSE. expression (:846) is never evaluated on
        # this card; with rn_emin=1e-10 it would return 1.0 m, a thousand times
        # NEMO's floor.
        nemo_derived_mxl_min=False,
        mxl_min=1.0e-3,
        # ORCA2 resolves ln_drg_OFF=.false.; tke_tke therefore applies the
        # bottom-friction Dirichlet value unconditionally at mbkt+1
        # (zdftke.F90:279-288).  nn_bc_bot is read for wave coupling but does
        # not guard this executed branch (declared/read only at :85/:762).
        bottom_tke_bc=True,
        # zdfiwm.F90's initialisation runs AFTER zdf_tke_init and REPLACES the
        # namelist backgrounds, because the wave field now supplies the
        # interior background: avmb becomes the molecular viscosity, avtb a
        # very small diffusive minimum, and the equatorial 2-D shape becomes
        # uniform.  The carried avt_k/avm_k seeds above are set BEFORE that
        # reset (zdfphy.f90:227-228) and keep the namelist values; these two
        # floors are read AFTER it, every step, inside tke_avn's
        # MAX(zav, avmb) / MAX(zav, avtb_2d*avtb) (zdftke.f90:709-710).
        kappaM_min=_ORCA2_IWM_AVMB,
        kappaH_min=_ORCA2_IWM_AVTB,
        # Decision 122 / round 307: vertical-mixing rung V1's certified
        # statements (gridladder-vmix rounds 6-11), each measured on this
        # card under both labels.  The compiled routines are byte-identical
        # to the V1 build: eosbn2.f90 rab_3d_t/bn2_t; zdf_sh2 at the
        # step-entry level (stprk3.f90:179 zdf_phy(kstp,Nbb,Nbb,Nrhs)),
        # pivot-row V face and stored r3u/r3v (zdfsh2.f90:98-108,
        # domqco.f90:266-269); zdftke.f90:420,423-426 and :466,472.
        nemo_bn2_source_rounded=True,
        nemo_sh2_step_entry_ssh=True,
        nemo_tke_solve_source_rounded=True,
        nemo_sh2_fold_top_v=True,
        nemo_tke_matrix_rhs_source_rounded=True,
        nemo_sh2_r3_source_rounded=True,
        nemo_sh2_r3_stored_reciprocal=True,
        # Decision 135 / round 312: V1's remaining certified forms, each
        # measured on this card under both labels (gridladder-vmix
        # 0b9443cef2).  nn_etau=1 (namelist_cfg) with nn_htau=1
        # (namelist_ref): the increment * wmask * tmask(1) and its EXP
        # (zdftke.f90:498-502), htau from native gphit (:864).
        etau_mode="below_ml",
        etau_htau_mode="latitude",
        nemo_etau_wmask=True,
        tke_htau_evaluation="nemo_scalar_libm",
        tke_etau_exponential_evaluation="nemo_scalar_libm",
        # nn_mxl=3: the literal raw length (:644-645) and the dummy-bottom
        # e3t(jpk) step of the bottom-up scan (:690-692).
        tke_mxl_raw_evaluation="nemo_literal",
        nemo_mxl_terminal_e3t=True,
        # nn_mxlice=2 stays 0: it reads SI3's hm_i, which this card does not
        # compute itself (Decision 135).
    )
    # Decision 122 / round 313: V4's NEMO-literal zdf_iwm (gridladder-vmix
    # 1fc44b9b98) with namelist_cfg's &namzdf_iwm: ln_mevar=.false. (:423),
    # ln_tsdiff=.true. (:424); and V3's literal zdf_ddm, ln_zdfddm=.true.,
    # rn_avts=1e-4, rn_hsbfr=1.6 (:393-395).  zdf_phy runs EVD, DDM, IWM in
    # that order (zdfphy.f90:359, :363, :372); salt gets its own matrix
    # because ln_zdfddm is on (trazdf.f90:175-176).
    iwm_config = model_config.physics.vertical_mixing.iwm._replace(
        enabled=True,
        form="nemo_literal",
        mevar=False,
        tsdiff=True,
        require_forcing_maps=True,
        # Pinned to the behaviour this card was measured with: the IWMConfig
        # default moved to NEMO's bn2 on 2026-10-06 (zdfiwm.F90:185-211).
        # Moving this card to "nemo_bn2" is the card owner's decision.
        n2_mode="insitu",
    )
    # NEMO's zdf_ddm switches are hard: pin the four RULE 5 widths to 0
    # (#2578 added them with smooth defaults; width 0 = the hard reference).
    ddm_config = model_config.physics.vertical_mixing.ddm._replace(
        enabled=True, form="nemo_literal", rn_avts=1.0e-4, rn_hsbfr=1.6,
        regime_width=0.0, n2_gate_width=0.0, k_max_width=0.0,
        avm_max_width=0.0)
    model_config = model_config._replace(
        physics=model_config.physics._replace(
            vertical_mixing=model_config.physics.vertical_mixing._replace(
                tke=tke_config, iwm=iwm_config, ddm=ddm_config)),
        # Decision 126: runoff at the surface only.  namelist_ref sets
        # ln_rnf_depth = ln_rnf_depth_ini = .false., so sbc_rnf_init takes
        # nk_rnf = 1 (sbcrnf.f90:486-489) and sbc_rnf_div the surface branch
        # (sbcrnf.f90:279-282); rn_dep_max = 150 is never read.
        runoff_depth_spread_m=0.0, runoff_depth_spread_map=None)
    # ORCA2 round 320 (Decision 122): lane B rung L2's certified isoneutral
    # block replaces the generic constant-1000 m2/s one: ln_traldf_lap/iso/msc,
    # nn_aht_ijk_t = 20, rn_Ud = 0.018 (EXP00 namelist_cfg:300-307), EOS-80
    # slopes.  Rung 0 and the OMT cards still state their own block.
    model_config = model_config._replace(gm_redi=orca2_l2_isoneutral_gm_redi())
    # ORCA2 round 323 (Decision 122): lane A rung L8's stage-3 Krhs walk with
    # the diffusive BBL, geothermal (ln_trabbc, nn_geoflx = 2) and full-column
    # damping (ln_tradmp, nn_zdmp = 0) in NEMO's order (EXP00
    # namelist_cfg:256-273, :325-330), and lane B rung L5's mixed-layer
    # eddies (ln_mle, namelist_cfg:310-313).  The step needs the deck's
    # geothermal_heating.nc and, each step, tra_dmp's target (sponge, nemo_kt).
    model_config = model_config._replace(
        **orca2_l8_krhs_selection(),
        physics=model_config.physics._replace(mle=orca2_l5_mle()))
    # ORCA2 round 325 (Decision 122, DECISION 151): lane A rung L9 = L8 plus
    # L3's eddy-induced velocity (gridladder e4f204272d): &namtra_eiv
    # ln_ldfeiv = T, nn_aei_ijk_t = 21, rn_Ue = 0.03, rn_Le = 200 km (EXP00
    # namelist_cfg:317-323), ln_eke_equ = F (namelist_ref:980).
    model_config = model_config._replace(
        gm_redi=orca2_l3_eiv_gm_redi(), rk3_stage3_l9_eiv_nemo_order=True)
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord._replace(nemo_r3t_stored_product=True,
                                 nemo_stage_faces_raw_mesh=True),
        land_mask=jnp.asarray(tmask[..., 0], dtype=jnp.float64),
        initial_state=state,
        iwm_forcing=_orca2_iwm_forcing(
            iwm_path, tmask[..., 0], metric["gphit"], metric["glamt"]),
        tracer_damping=build_orca2_damping_for_step(
            root, tmask, kt=1, dt_s=10800.0),
    )
    card = NEMOTestcaseCard(
        "ORCA2-zps",
        recipe,
        10800.0,
        2920,  # DECISION 142 (user, 2026-10-20): one year, deliberate; EXP00 runs 5840
        1,
        0,
        1,
        1000.0,
        10.0,   # rn_gambbl, read and inert with nn_bbl_adv = 0
        surface_boundary_condition="ncar_core_sbcblk",
        surface_input_operator="nemo_fld_read",
        unmeasured_features=(
            "staged_gm_eiv",
            "spatial_lateral_viscosity",
            "freshwater_budget_carry",
            "si3_jpl5_layered_prather_state",
        ),
        icebergs_enabled=False,
        iceberg_inputs=(),
    )
    validate_nemo_testcase_card(card)
    return card


# ---------------------------------------------------------------------------
# VORTEX (tests/VORTEX) -- the PARENT grid only.
#
# cpp_VORTEX.fcm:1 compiles ``key_xios key_agrif key_qco key_vco_1d key_RK3``.
# The shipped case runs a 1:3 AGRIF zoom; legoESM has no nesting, so this card
# is the ROOT grid alone and the oracle build drops ``key_agrif``.  Every
# ``#if defined key_agrif`` block in the user routines is then absent and the
# compiled arm is the ``Agrif_Root()`` one, which is what is transcribed.
#
# namelist_cfg:19-24 (namusr_def): rn_dx = rn_dy = 30000 m, rn_dz = 500 m,
# rn_ppgphi0 = 38.5 deg, rn_ppumax = 1.0 m/s, nn_rot = 0.
_VORTEX_DX_M = 30000.0
_VORTEX_DY_M = 30000.0
_VORTEX_DZ_M = 500.0
_VORTEX_PPGPHI0_DEG = 38.5
_VORTEX_PPUMAX_M_S = 1.0
# usrdef_nam.F90:96-97,121: kpi = NINT(1800e3/rn_dx)+3, kpk = NINT(5000/rn_dz)+1.
_VORTEX_NI = 63
_VORTEX_NJ = 63
_VORTEX_NK = 11
_VORTEX_NLEV = _VORTEX_NK - 1        # jpkm1 wet levels; record 11 is the dummy
_VORTEX_H_M = 5000.0                 # usrdef_zgr.F90:126,187 flat bottom


class _VortexResolution(NamedTuple):
    """One rung of decision 74's VORTEX resolution ladder, fully resolved.

    No field here is derived at use time: the card states the grid it runs on
    and the receipt prints it.  ``ni``/``nj`` ARE what ``usr_def_nam`` computes
    from ``rn_dx`` (usrdef_nam.F90:138-139, kpi = NINT(1800e3/rn_dx)+3), but
    they are written out so a card can never silently disagree with the deck
    NEMO was run with.
    """

    suffix: str          # card-name segment; empty for the shipped 30 km deck
    dx_m: float          # namusr_def rn_dx
    dy_m: float          # namusr_def rn_dy
    ni: int              # usr_def_nam kpi
    nj: int              # usr_def_nam kpj
    dt_s: float          # namdom  rn_Dt
    n_steps: int         # namrun  nn_itend (run length; inert for a kt<=10 ladder)
    oracle_tag: str      # the acquisition variant that produced its record


# THE RULE IS NEMO'S OWN, NOT A CHOICE.  tests/VORTEX ships an AGRIF zoom whose
# space and time refinement ratios are pinned at 3 3 3
# (tests/VORTEX/EXPREF/AGRIF_FixedGrids.in:2, "22 41 22 41 3 3 3"), and the
# child namelist NEMO ships for that zoom (tests/VORTEX/EXPREF/1_namelist_cfg)
# differs from the parent in exactly three values: rn_dx and rn_dy
# 30000 -> 10000 (:21-22), rn_Dt 2880 -> 960 (:43) and nn_itend 3000 -> 6000
# (:34), plus a &namagrif sponge block (:103-108) that is meaningless without a
# nest.  rn_dz = 500 (:23), rn_ppgphi0, rn_ppumax, nn_rot, nn_e = 48 (:222) and
# every physics switch are UNCHANGED, and ln_dynldf_OFF / ln_traldf_OFF hold in
# parent and child alike, so there is no viscosity or diffusivity to rescale.
# So: dx -> dx/r, dt -> dt/r, everything else held.  The 10 km rung IS NEMO's
# own child deck; the 15 km rung is the same rule at r = 2.
#
# nn_itend has no ratio rule (6000 is not 3*3000), so the 15 km rung keeps the
# parent's 3000 and the discrepancy is registered as DECISION_NEEDED in round
# 208's receipt.  It is inert for every gate: the ladders run ten steps and the
# oracle decks pin nn_itend = 10 at every resolution.
_VORTEX_RESOLUTIONS: dict[str, _VortexResolution] = {
    "30km": _VortexResolution(
        "", _VORTEX_DX_M, _VORTEX_DY_M, _VORTEX_NI, _VORTEX_NJ,
        2880.0, 3000, "round2/round3"),
    "15km": _VortexResolution(
        "-15km", 15000.0, 15000.0, 123, 123, 1440.0, 3000,
        "round208_res15"),
    "10km": _VortexResolution(
        "-10km", 10000.0, 10000.0, 183, 183, 960.0, 6000,
        "round208_res10"),
}
def _vortex_nint(value: float) -> int:
    """Fortran ``NINT``: round half AWAY FROM ZERO, not Python's half-to-even.

    No rung here lands on a .5 case, but ``round()`` would silently disagree
    with ``usr_def_nam`` on one that did, and the statement being transcribed
    is Fortran's, so it is transcribed with Fortran's rounding rule.
    """
    if value < 0.0:
        return -_vortex_nint(-value)
    return int(math.floor(value + 0.5))


def validate_vortex_resolution(rung: "_VortexResolution") -> None:
    """Refuse a rung whose written-out cell count is not NEMO's own.

    ``usrdef_nam.F90:138-139`` computes ``kpi = NINT(1800e3/rn_dx)+3`` and
    ``kpj`` likewise; this runs that arithmetic as a CHECK on the value the
    rung writes out, never as its source.  A rung that disagreed with it would
    run a different box than the deck it cites.
    """
    want = (_vortex_nint(1800.e3 / rung.dx_m) + 3,
            _vortex_nint(1800.e3 / rung.dy_m) + 3)
    if (rung.ni, rung.nj) != want:
        raise ValueError(
            f"VORTEX rung {rung.suffix or '30km'} states {rung.ni}x"
            f"{rung.nj} cells, which is not usr_def_nam's "
            f"NINT(1800e3/rn_dx)+3 = {want[0]}x{want[1]}")


for _rung in _VORTEX_RESOLUTIONS.values():
    validate_vortex_resolution(_rung)
del _rung
# nameos rn_a0 (namelist_cfg:132).  eosbn2.F90:1890-1895 reads nameos
# unconditionally, so usrdef_istate.F90:19,88 consumes 0.28 whichever equation
# of state is selected.
_VORTEX_RN_A0 = 0.28
# namelist_cfg:130-140 (&nameos): ln_seos = .true., rn_a0 = 0.28 and EVERY
# other coefficient zero.  Decision 69 (operator note BG) makes VORTEX the one
# card that runs NEMO's simplified equation of state instead of the campaign's
# TEOS-10, because this eddy's temperature was DEFINED by inverting it
# (usrdef_istate.F90:83-88) and no other law reproduces its balance.
# eosbn2.F90:300-302 is the statement:
#     zn = - rn_a0*(1 + 0.5*rn_lambda1*zt + rn_mu1*zh)*zt
#          + rn_b0*(1 - 0.5*rn_lambda2*zs - rn_mu2*zh)*zs
#          - rn_nu*zt*zs
# with zt = T - rn_T0 and zs = S - rn_S0 (eosbn2.F90:295-296) and the
# unset rn_T0/rn_S0 taking eosbn2.F90:89-90's 10 degC / 35 PSU.  With
# rn_b0 = rn_lambda1 = rn_lambda2 = rn_mu1 = rn_mu2 = rn_nu = 0 this is
# rho = rho0 - 0.28*(T - 10): linear in temperature, salinity-blind, and
# depth-blind, so the depth argument's convention cannot matter here.
_VORTEX_SEOS = NemoSEOSConfig(
    rho0=float(NEMO_CONSTANTS_CONFIG.rho_0),   # phycst.F90 rho0, 1026 kg/m3
    a0=_VORTEX_RN_A0,                          # namelist_cfg:132 rn_a0
    b0=0.0,                                    # namelist_cfg:133 rn_b0
    lambda1=0.0,                               # namelist_cfg:134 rn_lambda1
    lambda2=0.0,                               # namelist_cfg:135 rn_lambda2
    mu1=0.0,                                   # namelist_cfg:136 rn_mu1
    mu2=0.0,                                   # namelist_cfg:137 rn_mu2
    nu=0.0,                                    # namelist_cfg:138 rn_nu
    T0=10.0,                                   # eosbn2.F90:89  rn_T0 (unset)
    S0=35.0,                                   # eosbn2.F90:90  rn_S0 (unset)
)


def vortex_horizontal_coordinates(
    res: _VortexResolution | None = None,
) -> dict[str, np.ndarray]:
    """Transcribe ``usrdef_hgr.F90`` for ``nn_rot = 0`` (root grid).

    Positions are the source's own KILOMETRE coordinates: VORTEX uses
    ``glam``/``gphi`` as a Cartesian offset from the domain centre, and
    ``usrdef_istate`` multiplies them back by 1.e3.  Operand order is kept so
    the initial state reproduces the Fortran bit for bit.
    """

    res = res or _VORTEX_RESOLUTIONS["30km"]
    rad = math.pi / 180.0                            # phycst.F90:26
    omega = float(NEMO_CONSTANTS_CONFIG.Omega)       # phycst.F90:91
    radius = float(NEMO_CONSTANTS_CONFIG.R_earth)    # phycst.F90:37
    # usrdef_hgr.F90:83-84
    offset_x = (-float(res.ni - 1) + 1.0) * 0.5 * 1.e-3 * res.dx_m
    offset_y = (-float(res.nj - 1) + 1.0) * 0.5 * 1.e-3 * res.dy_m
    # usrdef_hgr.F90:103-104 -- mig/mjg minus one, the 0-based global index
    zti = np.arange(res.ni, dtype=np.float64)
    ztj = np.arange(res.nj, dtype=np.float64)
    # usrdef_hgr.F90:108-111 and :130-133 (the nn_rot==0 arm).  glamv = glamt,
    # glamf = glamu, gphiu = gphit, gphif = gphiv.
    lam_t = offset_x + res.dx_m * 1.e-3 * (zti - 0.5)
    lam_u = lam_t + res.dx_m * 1.e-3 * 0.5
    phi_t = offset_y + res.dy_m * 1.e-3 * (ztj - 0.5)
    phi_v = phi_t + res.dy_m * 1.e-3 * 0.5
    shape = (res.nj, res.ni)
    glamt = np.broadcast_to(lam_t[None, :], shape).copy()
    glamu = np.broadcast_to(lam_u[None, :], shape).copy()
    gphit = np.broadcast_to(phi_t[:, None], shape).copy()
    gphiv = np.broadcast_to(phi_v[:, None], shape).copy()
    # usrdef_hgr.F90:174-177 -- the beta-plane Coriolis.  The km position is
    # scaled back to metres INSIDE the product, exactly as the source writes it.
    beta = 2.0 * omega * math.cos(rad * _VORTEX_PPGPHI0_DEG) / radius
    f0 = 2.0 * omega * math.sin(rad * _VORTEX_PPGPHI0_DEG)
    return {
        "glamt": glamt, "glamu": glamu, "glamv": glamt.copy(),
        "glamf": glamu.copy(),
        "gphit": gphit, "gphiu": gphit.copy(), "gphiv": gphiv,
        "gphif": gphiv.copy(),
        "ff_t": f0 + beta * gphit * 1.e+3,
        "ff_f": f0 + beta * gphiv * 1.e+3,
        "f0": f0, "beta": beta,
    }


def _vortex_grid(source: dict[str, np.ndarray], res: _VortexResolution | None = None):
    """Uniform 30 km Cartesian beta-plane with NEMO's own Coriolis operands.

    ``create_beta_plane_cgrid_geometry`` already evaluates ``f0 + beta*y`` at
    each stagger from its own ``y``; the origins below align those ``y`` with
    ``gphit``/``gphiv``.  The f arrays are nevertheless replaced by the
    transcribed ones so the card carries the source's ``(beta*phi_km)*1e3``
    operand order rather than a re-derivation in metres.
    """

    res = res or _VORTEX_RESOLUTIONS["30km"]
    grid = create_beta_plane_cgrid_geometry(
        res.nj, res.ni,
        dx_m=res.dx_m, dy_m=res.dy_m,
        f0=source["f0"], beta=source["beta"],
        # y_c[j] = origin + (j+1/2)dy must equal gphit[j]*1e3.
        x_origin_m=float(source["glamt"][0, 0]) * 1.e3 - 0.5 * res.dx_m,
        y_origin_m=float(source["gphit"][0, 0]) * 1.e3 - 0.5 * res.dy_m,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        cartesian_pseudo_lat=True,
        dtype=jnp.float64,
    )
    ff_t = source["ff_t"]
    ff_f = source["ff_f"]
    # The model's face arrays carry one redundant west/south record.  f here
    # depends on j alone, so the U array is a pure broadcast and the extra V
    # row is the affine continuation one cell south of gphiv[0].
    f_u = np.ascontiguousarray(
        np.broadcast_to(ff_t[:, :1], (res.nj, res.ni + 1)))
    f_v = np.concatenate(
        [ff_f[:1] - (ff_f[1:2] - ff_f[:1]), ff_f], axis=0)
    return grid._replace(
        f_T=jnp.asarray(ff_t, dtype=jnp.float64),
        f_u=jnp.asarray(f_u, dtype=jnp.float64),
        f_v=jnp.asarray(f_v, dtype=jnp.float64),
        ff_f=jnp.asarray(ff_f, dtype=jnp.float64),
    )


def _vortex_analytic_scalars() -> dict[str, float]:
    """The scalars shared by ``usr_def_istate`` and ``usr_def_istate_ssh``."""

    omega = float(NEMO_CONSTANTS_CONFIG.Omega)
    rad = math.pi / 180.0
    # usrdef_istate.F90:69-75 (identical at :169-174 in the ssh routine)
    f0 = 2.0 * omega * math.sin(rad * _VORTEX_PPGPHI0_DEG)
    umax = _VORTEX_PPUMAX_M_S * math.copysign(1.0, f0)
    lam = math.sqrt(2.0) * 60.e3
    n2 = 3.e-3 ** 2
    height = 0.5 * 5000.0
    p0 = (float(NEMO_CONSTANTS_CONFIG.rho_0) * f0 * umax * lam
          * math.sqrt(math.exp(1.0) / 2.0))
    return {"f0": f0, "lam": lam, "n2": n2, "H": height, "P0": p0}


def vortex_initial_state_fields(
    source: dict[str, np.ndarray], tmask, *, ht_0=None,
):
    """Transcribe ``usrdef_istate.F90`` in NEMO's own execution order.

    THE ORDER IS THE SOURCE'S: ``rst_read_ssh`` (restart.F90:461) calls
    ``usr_def_istate_ssh`` FIRST, ``dom_qco_zgr`` (domqco.F90:124) then builds
    ``r3t`` from that ssh, and only afterwards does ``istate.F90:127-130`` hand
    ``gdept(:,:,:,Kbb)`` -- the LIVE, ssh-stretched depth
    (domzgr_substitute.h90:139) -- to ``usr_def_istate``.  T, u and v are
    therefore functions of the stretched depth, not of ``gdept_1d``.

    Returns ``(ssh, T, S, u, v)`` on NEMO's own T/U/V index convention.
    """

    scalars = _vortex_analytic_scalars()
    grav = float(NEMO_CONSTANTS_CONFIG.g)
    rho0 = float(NEMO_CONSTANTS_CONFIG.rho_0)
    p0, lam, height = scalars["P0"], scalars["lam"], scalars["H"]
    tmask = np.asarray(tmask, dtype=np.float64)
    surface = tmask[:, :, 0]

    def gaussian(lam_km, phi_km):
        zx = np.asarray(lam_km) * 1.e3
        zy = np.asarray(phi_km) * 1.e3
        return np.exp(-(zx ** 2 + zy ** 2) / lam ** 2), zx, zy

    # --- usr_def_istate_ssh, usrdef_istate.F90:177-183 ---------------------
    bell_t, _, _ = gaussian(source["glamt"], source["gphit"])
    a_ssh = (-p0 * (1.0 - math.exp(-height))
             / (grav * (height - 1.0 + math.exp(-height))))
    rho_ssh = rho0 + a_ssh * bell_t
    ssh = p0 * bell_t / (rho_ssh * grav) * surface

    # --- domqco.F90:160 with domain.F90:158's reciprocal ------------------
    # ``ht_0`` is domain.F90:139-144's SUM_k e3t_0*tmask.  On the flat cards
    # every wet column is 5000 m, which is why the shipped decks could state
    # it as a scalar; a card with topography MUST pass its own, because the
    # depth handed to usr_def_istate is gdept_1d(k)*(1+ssh/ht_0) and nothing
    # else about the initial state sees the bottom.  Round 212 measured this:
    # it is the whole of the 2.787e-05 K difference between NEMO's seamount
    # and flat runs at kt=1, reproduced to the bit.
    if ht_0 is None:
        ht_0 = _VORTEX_H_M * surface
    ht_0 = np.asarray(ht_0, dtype=np.float64)
    r1_ht_0 = surface / (ht_0 + 1.0 - surface)
    r3t = ssh * r1_ht_0
    # domzgr_substitute.h90:139 -- gdept(Kbb) = gdept_0 * (1 + r3t(Kbb))
    gdept_1d = (np.arange(_VORTEX_NLEV, dtype=np.float64) + 0.5) * _VORTEX_DZ_M
    gdept = gdept_1d[None, None, :] * (1.0 + r3t[:, :, None])

    # --- temperature, usrdef_istate.F90:78-90 -----------------------------
    rho1 = rho0 * (1.0 + scalars["n2"] * gdept / grav)
    # EXP(zdt-zH) is evaluated only on the zdt < zH arm; clipping the argument
    # keeps the taken arm bit-identical and stops the deep levels overflowing.
    anomaly = (p0 * (1.0 - np.exp(np.minimum(gdept - height, 0.0)))
               * bell_t[:, :, None]
               / (grav * (height - 1.0 + math.exp(-height))))
    rho1 = np.where(gdept < height, rho1 - anomaly, rho1)
    temperature = (20.0 + (rho0 - rho1) / _VORTEX_RN_A0) * tmask
    salinity = 35.0 * tmask                       # usrdef_istate.F90:93

    # --- velocities, usrdef_istate.F90:96-139 -----------------------------
    a_vel = 2.0 * p0 / (scalars["f0"] * rho0 * lam ** 2)
    bell_u, _, zy_u = gaussian(source["glamu"], source["gphiu"])
    bell_v, zx_v, _ = gaussian(source["glamv"], source["gphiv"])

    def profile(depth):
        return ((height - 1.0 - depth
                 + np.exp(np.minimum(depth - height, 0.0)))
                / (height - 1.0 + math.exp(-height)))

    # ji+1 / jj+1 reach the closed land ring, whose tmask is zero; NEMO's own
    # DO_2D(0,0,0,0) plus the lbc_lnk at :141 leaves the same zeros there.
    east = np.concatenate([tmask[:, 1:], np.zeros_like(tmask[:, :1])], axis=1)
    north = np.concatenate([tmask[1:], np.zeros_like(tmask[:1])], axis=0)
    depth_u = 0.5 * (gdept + np.concatenate(
        [gdept[:, 1:], np.zeros_like(gdept[:, :1])], axis=1))
    depth_v = 0.5 * (gdept + np.concatenate(
        [gdept[1:], np.zeros_like(gdept[:1])], axis=0))
    u = np.where(
        depth_u < height,
        a_vel * profile(depth_u) * zy_u[:, :, None] * bell_u[:, :, None],
        0.0) * tmask * east
    v = np.where(
        depth_v < height,
        -(a_vel * profile(depth_v) * zx_v[:, :, None] * bell_v[:, :, None]),
        0.0) * tmask * north
    return ssh, temperature, salinity, u, v


def _vortex_barotropic_velocity(
    ssh, u, v, tmask, res: _VortexResolution | None = None, *,
    e3u_0=None, e3v_0=None, hu_0=None, hv_0=None,
):
    """Transcribe ``istate.F90:149-154`` (the RK3 ``Kbb`` arm).

    ``e3u(Kbb)`` and ``r1_hu(Kbb)`` are the key_qco macros
    (domzgr_substitute.h90:127,136), so the ``(1+r3u)`` factor is applied in
    the accumulation and removed in the divisor as two separate statements --
    it does not cancel in the bits.
    """

    res = res or _VORTEX_RESOLUTIONS["30km"]
    tmask = np.asarray(tmask, dtype=np.float64)
    umask = tmask * np.concatenate(
        [tmask[:, 1:], np.zeros_like(tmask[:, :1])], axis=1)
    vmask = tmask * np.concatenate(
        [tmask[1:], np.zeros_like(tmask[:1])], axis=0)
    su = umask[:, :, 0]
    sv = vmask[:, :, 0]
    # domain.F90:143-144,:159 -- h*_0 = SUM_k e3*_0*mask and
    # r1_h*_0 = mask / (h*_0 + 1 - mask).  The flat cards' uniform 5000 m
    # column is the special case; a partial-cell card passes its own.
    if hu_0 is None:
        hu_0 = _VORTEX_H_M * su
    if hv_0 is None:
        hv_0 = _VORTEX_H_M * sv
    r1_hu_0 = su / (np.asarray(hu_0, dtype=np.float64) + 1.0 - su)
    r1_hv_0 = sv / (np.asarray(hv_0, dtype=np.float64) + 1.0 - sv)
    # domqco.F90:166-169 with this mesh's uniform e1e2t (r1_e1e2u = 1/e1e2u).
    area = res.dx_m * res.dy_m
    ssh_east = np.concatenate([ssh[:, 1:], np.zeros_like(ssh[:, :1])], axis=1)
    ssh_north = np.concatenate([ssh[1:], np.zeros_like(ssh[:1])], axis=0)
    r3u = 0.5 * (area * ssh + area * ssh_east) * r1_hu_0 * (1.0 / area)
    r3v = 0.5 * (area * ssh + area * ssh_north) * r1_hv_0 * (1.0 / area)
    # domzgr_substitute.h90:127 -- e3u(Kbb) = e3u_0(i,j,k)*(1+r3u*umask).
    # E3u_0 is e3t_1d(k) under key_vco_1d (a scalar here, the ladder being
    # uniform) and e3u_3d(i,j,k) under key_vco_1d3d.
    e3u_ref = (np.full((_VORTEX_NLEV,), _VORTEX_DZ_M) if e3u_0 is None
               else np.asarray(e3u_0, dtype=np.float64))
    e3v_ref = (np.full((_VORTEX_NLEV,), _VORTEX_DZ_M) if e3v_0 is None
               else np.asarray(e3v_0, dtype=np.float64))
    uu_b = np.zeros_like(su)
    vv_b = np.zeros_like(sv)
    for k in range(_VORTEX_NLEV):                  # DO_3D ... 1, jpkm1
        e3u = (e3u_ref[k] if e3u_ref.ndim == 1 else e3u_ref[:, :, k]) * (
            1.0 + r3u)
        e3v = (e3v_ref[k] if e3v_ref.ndim == 1 else e3v_ref[:, :, k]) * (
            1.0 + r3v)
        uu_b = uu_b + e3u * u[:, :, k] * umask[:, :, k]
        vv_b = vv_b + e3v * v[:, :, k] * vmask[:, :, k]
    return uu_b * (r1_hu_0 / (1.0 + r3u)), vv_b * (r1_hv_0 / (1.0 + r3v))


# Round 1 declared two gaps here, both of them the SAME missing operator seen
# from the two sides NEMO runs it on.  Round 2 transcribed it
# (vorticity_scheme="een_planetary" plus the matching barotropic arm), so the
# tuple is EMPTY and the card no longer fails its execution gate.  It is kept
# as a named symbol because the card validator checks the card against it: a
# future gap is declared by adding to this tuple, never by dropping the check.
VORTEX_UNMEASURED: tuple[str, ...] = ()


def build_vortex_zco_card(
    momentum: str = "flux", resolution: str = "30km",
) -> NEMOTestcaseCard:
    """VORTEX root grid: a beta-plane box with a flat 5000 m zco bottom.

    ``resolution`` picks one rung of decision 74's ladder: ``"30km"`` is the
    shipped deck (63x63x10), ``"15km"`` and ``"10km"`` are NEMO's own
    refinement rule applied to it (123x123x10 and 183x183x10).  Every
    resolved value is stated in ``_VORTEX_RESOLUTIONS``; nothing about the
    grid is defaulted here.

    ``momentum`` picks which of the two VORTEX decks this card is (decision
    73).  ``"flux"`` is the shipped deck -- flux-form third-order upstream
    momentum, where the energy-and-enstrophy triad degenerates to a Coriolis
    operator.  ``"vector"`` is the ORCA2/GYRE momentum scheme set, where the
    same triad runs on the live relative vorticity and the kinetic-energy
    gradient and vertical momentum advection join the step.  Everything else
    -- geometry, initial state, equation of state, tracer program, free
    surface, vertical physics -- is shared, which is what makes the pair a
    controlled comparison.
    """
    if momentum not in ("flux", "vector"):
        raise ValueError(
            f"unknown VORTEX momentum deck {momentum!r}; expected 'flux' "
            "(ln_dynadv_up3) or 'vector' (ln_dynadv_vec)")
    if resolution not in _VORTEX_RESOLUTIONS:
        raise ValueError(
            f"unknown VORTEX resolution {resolution!r}; expected one of "
            f"{sorted(_VORTEX_RESOLUTIONS)}")
    res = _VORTEX_RESOLUTIONS[resolution]

    source = vortex_horizontal_coordinates(res)
    grid = _vortex_grid(source, res)
    wet = _closed_box_mask(res.nj, res.ni)
    wet_np = np.asarray(wet)
    bathymetry = wet * _VORTEX_H_M
    native_3d = (res.nj, res.ni, _VORTEX_NLEV)
    tmask = np.broadcast_to(wet_np[..., None], native_3d)
    thickness = np.full(native_3d, _VORTEX_DZ_M)
    gdept_1d = (np.arange(_VORTEX_NLEV, dtype=np.float64) + 0.5) * _VORTEX_DZ_M
    gdepw_1d = np.arange(_VORTEX_NLEV, dtype=np.float64) * _VORTEX_DZ_M
    u_wet = wet_np * np.roll(wet_np, -1, axis=1)
    u_wet[:, -1] = 0.0
    v_wet = wet_np * np.roll(wet_np, -1, axis=0)
    v_wet[-1, :] = 0.0
    fe3mask = np.asarray(nemo_fe3mask_from_tmask(jnp.asarray(tmask)))
    # namelist_cfg:99 rn_shlat = 0 (free slip), so dommsk.F90 leaves fmask
    # equal to the four-T-cell product it copied into fe3mask.
    fmask = fe3mask
    umask_3d = np.broadcast_to(u_wet[..., None], native_3d)
    vmask_3d = np.broadcast_to(v_wet[..., None], native_3d)
    area = np.full((res.nj, res.ni), res.dx_m * res.dy_m)
    metric = np.full((res.nj, res.ni), res.dx_m)
    operands = NemoEENBarotropicOperands(
        ff_f=np.asarray(grid.ff_f),
        e3u_0=thickness, e3v_0=thickness, e3f_0=thickness,
        umask=umask_3d, vmask=vmask_3d,
        fmask=fmask, fe3mask=fe3mask,
        hu_0=_VORTEX_H_M * u_wet,
        hv_0=_VORTEX_H_M * v_wet,
        # domain.F90:149-152 builds the F-column depth from the V masks.
        hf_0=np.sum(
            thickness * vmask_3d * np.roll(vmask_3d, -1, axis=1), axis=-1),
        e1t=metric, e2t=metric, e1u=metric, e2u=metric,
        e1v=metric, e2v=metric, e1f=metric, e2f=metric,
    )
    z_ref = create_z_star_from_thicknesses(
        jnp.full((_VORTEX_NLEV,), _VORTEX_DZ_M),
        t_depth_ref_m=gdept_1d,
        nemo_gdept_0_m=np.broadcast_to(gdept_1d, native_3d),
        nemo_gdepw_0_m=np.broadcast_to(gdepw_1d, native_3d),
        nemo_e3t_0_m=thickness,
        # usrdef_zgr.F90:140-152: the depth<->e3 round trip returns a uniform
        # ladder, so e3w_1d is exactly rn_dz on every record including the
        # first (e3w_1d(1) = 2*(dept(1)-depw(1)) = rn_dz).
        nemo_e3w_0_m=thickness,
        nemo_hu_0_m=_VORTEX_H_M * u_wet,
        nemo_hv_0_m=_VORTEX_H_M * v_wet,
        nemo_e1e2t_m=area, nemo_e1e2u_m=area, nemo_e1e2v_m=area,
        nemo_e2u_m=metric, nemo_e1v_m=metric,
        nemo_een_barotropic_m=operands,
    )
    bottom = jnp.where(wet > 0.0, _VORTEX_NLEV - 1, -1)
    z_coord = create_full_step_coordinate(z_ref, bottom)
    ssh, temperature, salinity, u, v = vortex_initial_state_fields(
        source, tmask)
    uu_b, vv_b = _vortex_barotropic_velocity(ssh, u, v, tmask, res)
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord,
        T_water_init_C=0.0, T_deep=0.0, S_uniform=0.0,
        H_max=_VORTEX_H_M,
        land_mask_override=wet,
        H_bathy_override=bathymetry,
        nemo_prognostic_barotropic_velocity=True,
    )
    # The model's face arrays carry one redundant west/south record; the
    # phase-2 geometry mapping is model[:, 1:] == NEMO's own U column.
    zeros_u = np.zeros((res.nj, 1, _VORTEX_NLEV))
    zeros_v = np.zeros((1, res.ni, _VORTEX_NLEV))
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(temperature, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.asarray(salinity, dtype=jnp.float64)),
        u=state.u.replace(data=jnp.asarray(
            np.concatenate([zeros_u, u], axis=1), dtype=jnp.float64)),
        v=state.v.replace(data=jnp.asarray(
            np.concatenate([zeros_v, v], axis=0), dtype=jnp.float64)),
        eta=state.eta.replace(data=jnp.asarray(ssh, dtype=jnp.float64)),
        uu_b=state.uu_b.replace(data=jnp.asarray(
            np.concatenate([np.zeros((res.nj, 1)), uu_b], axis=1),
            dtype=jnp.float64)),
        vv_b=state.vv_b.replace(data=jnp.asarray(
            np.concatenate([np.zeros((1, res.ni)), vv_b], axis=0),
            dtype=jnp.float64)),
    )
    # namelist_cfg:204-216: ln_bt_fw=T, nn_bt_flt=3, rn_bt_alpha=.07 and
    # ln_bt_auto=.false. with nn_e=48, so the substep count is PINNED by the
    # namelist -- it is not the resolved auto value the tanks use.
    model_config = _model_config(
        barotropic_time_filter="nemo_ab3am4",
        nemo_barotropic_filter_alpha=0.07,
        n_barotropic_substeps=48,
        bbl_adv_option=0, bbl_gamma_s=0.0,
        bbl_diffusive_option=0, bbl_aht_m2_s=0.0,
        whole_step_identity=("vortex_flux_up3_een" if momentum == "flux"
                             else "vortex_vector_een_c2"),
        tke_langmuir_evaluation=None,
    )
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=wet,
        initial_state=state,
    )
    # namelist_cfg:32,41 at 30 km (nn_itend = 3000 at rn_Dt = 2880 s); the
    # refined rungs carry their own rn_Dt and run length, both resolved in
    # _VORTEX_RESOLUTIONS from NEMO's shipped child deck.
    stem = "VORTEX-zco" if momentum == "flux" else "VORTEX_VEC-zco"
    card = NEMOTestcaseCard(
        stem.replace("-zco", f"{res.suffix}-zco"),
        recipe, res.dt_s, res.n_steps, 1, 0, 0, 0.0, 0.0,
        unmeasured_features=VORTEX_UNMEASURED,
    )
    validate_nemo_testcase_card(card)
    return card


# --- Decision 88 (user, 2026-10-03): VORTEX WITH TOPOGRAPHY ---------------
# The bathymetry is an EXPLICIT field recipe, stated here with every
# constant printed, exactly as the NEMO hook states it
# (scripts/validate/ocean_fidelity/testcases/nemo_testcase_l1_vortex/
#  vortex_smt_usrdef_zgr.F90):
#
#     h(x,y) = H0 - A * exp( -((x-x0)^2 + (y-y0)^2) / L^2 )
#
# H0, A, L and the 300 km westward offset are the user's (decision 88).
# glamt/gphit are in KILOMETRES in this configuration
# (tests/VORTEX/MY_SRC/usrdef_hgr.F90:78) and glamt increases with i at
# nn_rot = 0 (:108), so WEST is -glamt and x0 is negative.
_VORTEX_SMT_H0_M = 5000.0        # far-field depth              [m]
_VORTEX_SMT_A_M = 1000.0         # seamount height              [m]
_VORTEX_SMT_L_M = 150.0e3        # Gaussian radius              [m]
_VORTEX_SMT_X0_M = -300.0e3      # centre, i-direction          [m]
_VORTEX_SMT_Y0_M = 0.0           # centre, j-direction          [m]
# tests/OVERFLOW/MY_SRC/usrdef_zgr.F90:204 -- ze3min = 0.1 * rn_dz.
_VORTEX_SMT_ZE3MIN_M = 0.1 * _VORTEX_DZ_M

# --- seamount mini-ladder rung SMT-1 (decision 93): ORCA2 rung 0's namzdf ---
# orca2_rounds/round83/acquisition/orca2_rung0_restart_list_10step_a_np2/
# namelist_cfg:417 / :418 / :411.
_SMT1_RN_AVM0 = 1.2e-4           # background vertical viscosity   [m2/s]
_SMT1_RN_AVT0 = 1.2e-5           # background vertical diffusivity [m2/s]
_SMT1_RN_EVD = 100.0             # enhanced vertical diffusion     [m2/s]

# --- rung SMT-2 (decision 93): ORCA2 rung 0's LINEAR bottom drag ---
# The rung-0 namelist writes ONE line, `&namdrg ln_lin = .true.`
# (namelist_cfg:270), and takes every companion from the reference namelist:
# &namdrg_bot rn_Cd0 = 1.e-3 (namelist_ref:834), rn_Uc0 = 0.4 (:835),
# ln_boost = .false. (:839), and &namdrg ln_drgimp = .true. (:817).
# zdfdrg.f90 np_lin then stores, once for the whole run,
#     rCd0_bot = rn_Cd0 * ssmask ;  rCdU_bot = - rCd0_bot * rn_Uc0
# i.e. a CONSTANT -4.0e-4 m/s on every wet column, never updated
# (l_zdfdrg = .FALSE.).
_SMT2_RN_CD0 = 1.0e-3            # linear drag coefficient         [-]
_SMT2_RN_UC0 = 0.4               # linear-law reference velocity   [m/s]


def _nemo_linear_bottom_drag(model_config):
    """namdrg ln_lin with namelist_ref's &namdrg_bot and ln_drgimp = T, as ONE
    composition (SMT-2; grid-ladder G7): see the SMT-2 block's derivation."""

    return model_config._replace(
        bottom_drag=model_config.bottom_drag._replace(
            bottom_drag_scheme="nemo_linear",
            bottom_drag_cd0=_SMT2_RN_CD0,
            bottom_drag_uc0=_SMT2_RN_UC0,
            # np_lin reads neither of these; they are stated so the card
            # records what the namelist resolved rather than leaving the
            # library default to speak for the run.
            bottom_drag_cdmax=0.1,
            bottom_drag_z0=3.0e-3,
            bottom_drag_ke0=2.5e-3,
            # ln_boost = .false.: no regional boost, and NEMO applies the
            # drag to the bottom cell alone, never over a K&E99 band.
            bottom_drag_bbl_thickness=0.0,
            bottom_drag_bg_velocity=0.0,
            bottom_drag_r=0.0,
        ),
        zdf_drag_in_matrix=True,
        zdf_baroclinic_only=True,
        barotropic_drag_substep=True,
    )


# --- rung SMT-3 (decision 93): ORCA2 rung 0's namtra_ldf ------------
_SMT3_RN_UD = 0.018              # lateral diffusive velocity       [m/s]
_SMT3_RN_LD = 200.0e3            # lateral diffusive length         [m]
_ORCA2_EIV_RN_UE = 0.03          # namtra_eiv.rn_Ue                 [m/s]
_ORCA2_EIV_RN_LE = 200.0e3       # namtra_eiv.rn_Le                 [m]


def _orca2_isoneutral_gm_redi(
    kappa_redi: float,
    *, slope_prd_evaluation: str = "nemo_literal", north_fold: bool = False,
    redi_flux_reference_thickness_evaluation: str = "tpoint_alias",
    redi_flux_geometry_stage: str = "step_entry", slope_uv_source_rounding: bool = False,
    redi_a33_source_ordering: bool = False,
    redi_flux_stored_face_ratios: bool = False,
    eddy_induced_velocity: bool = False,
):
    """ORCA2's shared standard-isoneutral ``&namtra_ldf`` selection.

    ``kappa_redi`` records the nominal/equatorial scalar; mode 20's executed
    coefficient is evaluated independently at U and V points from ``rn_Ud``
    and the live metrics.  Both VORTEX SMT-3 and grid-ladder L2 call this one
    constructor so the ORCA2 block cannot drift between cards.
    """

    from legoesm.ocean.physics.lateral_mixing.config import (
        GMRediConfig,
        TreguierConfig,
        VisbeckConfig,
    )
    aei0 = 0.5 * _ORCA2_EIV_RN_UE * _ORCA2_EIV_RN_LE
    return GMRediConfig(
        kappa_GM=aei0 if eddy_induced_velocity else 0.0,
        kappa_Redi=kappa_redi,
        S_max=0.01,
        visbeck=VisbeckConfig(enabled=False),
        treguier=TreguierConfig(
            enabled=eddy_induced_velocity, aei0=aei0, kappa_min=0.0),
        slope_scheme="nemo_iso_lap",
        gm_bolus_advection=("through_fct" if eddy_induced_velocity else "centred"),
        gm_bolus_kappa_face_average=eddy_induced_velocity,
        slope_density="neutral",
        slope_limit="nemo_cap",
        slope_positions="nemo_native",
        nemo_mld_slope_ramp=True,
        mld_criterion="n2_integral",
        slope_n2="nemo_bn2",
        slope_n2_evaluation="carried_step_entry",
        slope_prd_geometry_stage="before_step",
        slope_prd_evaluation=slope_prd_evaluation,
        slope_metric_evaluation="nemo_reciprocal",
        slope_uv_source_rounding=slope_uv_source_rounding,
        slope_face_thickness_evaluation="nemo_qco_live",
        redi_flux_face_thickness_evaluation="nemo_qco_live",
        redi_divisor_thickness_evaluation="nemo_qco_live",
        redi_flux_reference_thickness_evaluation=(
            redi_flux_reference_thickness_evaluation),
        redi_flux_geometry_stage=redi_flux_geometry_stage,
        slope_depth_evaluation="nemo_qco_live_literal",
        nemo_slope_shapiro=True,
        nemo_slope_north_fold=north_fold,
        kappa_redi_lat_scaling=True,
        kappa_redi_horizontal_evaluation="nemo_metric_literal",
        kappa_redi_diffusive_velocity=_SMT3_RN_UD,
        redi_vertical_skew_evaluation="nemo_literal",
        redi_a33_evaluation="nemo_literal",
        redi_a33_source_ordering=redi_a33_source_ordering,
        redi_flux_stored_face_ratios=redi_flux_stored_face_ratios,
        redi_w_slope_stage_evaluation="nemo_post_slope_pair",
        treguier_vertical_reduction_evaluation=(
            "nemo_left" if eddy_induced_velocity else "tree"),
        treguier_sqrt_evaluation=(
            "nemo_forward_exact" if eddy_induced_velocity else "guarded_floor"),
        msc_stabilize=True,
        implicit_K33=True,
    )

def orca2_l2_isoneutral_gm_redi():
    """Lane B rung L2's certified isoneutral selection (gridladder-vmix 51b2582f5e).

    The same arguments as the L2 card; the scalar records the nominal
    0.5*rn_Ud*rn_Ld, mode 20 evaluates the executed coefficient per face.
    """

    return _orca2_isoneutral_gm_redi(
        0.5 * _SMT3_RN_UD * _SMT3_RN_LD, slope_prd_evaluation="nemo_eos80_literal",
        north_fold=True, redi_flux_reference_thickness_evaluation="nemo_native",
        redi_flux_geometry_stage="rk3_kmm", slope_uv_source_rounding=True,
        redi_a33_source_ordering=True,
        redi_flux_stored_face_ratios=True)


def orca2_l3_eiv_gm_redi():
    """Lane B rung L3's certified selection (gridladder-vmix fb02c4b29f).

    L2's arguments plus ORCA2's eddy-induced velocity (&namtra_eiv:
    ln_ldfeiv, nn_aei_ijk_t = 21, aei0 = 0.5*rn_Ue*rn_Le).
    """

    return _orca2_isoneutral_gm_redi(
        0.5 * _SMT3_RN_UD * _SMT3_RN_LD, slope_prd_evaluation="nemo_eos80_literal",
        north_fold=True, redi_flux_reference_thickness_evaluation="nemo_native",
        redi_flux_geometry_stage="rk3_kmm", slope_uv_source_rounding=True,
        redi_a33_source_ordering=True,
        redi_flux_stored_face_ratios=True, eddy_induced_velocity=True)


def orca2_l8_krhs_selection() -> dict[str, object]:
    """Lane A rung L8's certified stage-3 Krhs selectors (gridladder ce9636bc1f).

    zero Krhs -> tra_adv -> tra_sbc -> tra_qsr -> tra_ldf -> tra_bbc ->
    tra_bbl -> tra_dmp (stprk3_stg.f90:600-749); ORCA2's diffusive BBL
    (nn_bbl_ldf = 1, rn_ahtbbl = 1000, rn_gambbl = 10, read and inert with
    nn_bbl_adv = 0).  The card must also carry L2, FCT and the stage-3
    written order, as the model's L8 guard requires.
    """

    return {
        "rk3_stage3_tracer_krhs_nemo_order": True,
        "rk3_stage3_geothermal_nemo_written": True,
        "rk3_stage3_geothermal_after_ldf_nemo_order": True,
        "rk3_stage3_damping_after_geothermal_nemo_order": True,
        "rk3_stage3_l8_nemo_order": True,
        "bbl_nemo_stage3_krhs": True,
        "bbl_nemo_pivot_ghost": True,
        "rk3_end_of_stage_pivot_fold": True,
        "bbl_adv_option": 0, "bbl_diffusive_option": 1,
        "bbl_aht_m2_s": 1000.0, "bbl_gamma_s": 10.0,
    }


def orca2_l5_mle():
    """Lane B rung L5's certified mixed-layer eddies (gridladder-vmix 43071fbf2).

    &namtra_mle as ORCA2 resolves it (ln_mle = T over namelist_ref's
    nn_mle = 1, rn_ce = 0.06, rn_lat = 20, rn_rho_c_mle = 0.01, nn_mld_uv =
    0, nn_conv = 0), through NEMO's stage-3 FCT transports.
    """
    from legoesm.ocean.physics.lateral_mixing.mle import MLEConfig

    return MLEConfig(
        ce=0.06, lat_ref_deg=20.0, rho_c_mle=0.01, ref_depth_m=10.0,
        mld_uv="min", no_mle_in_convection=False, max_grid_scale_m=111.0e3,
        through_fct=True, nemo_association=True)


# --- rung SMT-4 (decision 93): ORCA2 rung 0's namdyn_ldf ----------
# Decision 93 replaces ORCA2's unavailable file-backed coefficient only with
# mode 20. ldfdyn.f90:311/:342-346 evaluates 0.5*rn_Uv*MAX(e1,e2).
_SMT4_RN_UV = 0.1                # lateral viscous velocity         [m/s]
_SMT4_RN_LV = 10.0e3             # stated reference length          [m]


def vortex_smt_bathymetry(glamt_km, gphit_km) -> np.ndarray:
    """The seamount, in the hook's own association (usrdef_zgr:167-170)."""
    zx = np.asarray(glamt_km, dtype=np.float64) * 1.0e3 - _VORTEX_SMT_X0_M
    zy = np.asarray(gphit_km, dtype=np.float64) * 1.0e3 - _VORTEX_SMT_Y0_M
    return _VORTEX_SMT_H0_M - _VORTEX_SMT_A_M * np.exp(
        -(zx * zx + zy * zy) / (_VORTEX_SMT_L_M * _VORTEX_SMT_L_M))


def vortex_smt_partial_cell_geometry(source: dict[str, np.ndarray]):
    """NEMO's resolved zps geometry for the seamount deck, statement by statement.

    Returns ``(zht, k_bot, e3t, e3u, e3v, e3f)`` with ``k_bot`` ONE-BASED and
    the scale factors carrying NEMO's ``jpk`` records (``_VORTEX_NLEV + 1``);
    record ``jpk`` is the below-bottom copy NEMO writes at ``ik+1``.

    THE LAND RING IS NOT MASKED HERE, and that is NEMO's own order, not an
    oversight: ``dom_zgr`` turns the first and last inner global row and
    column into land only AFTER ``usr_def_zgr`` returns
    (src/OCE/DOM/domzgr.F90:303-315), so those columns leave the hook with
    ``k_top = 1`` and a partial bottom cell.  ``mesh_mask.nc`` of the NEMO
    run shows exactly that (``mbathy = 10`` and ``e3t = 499.99997817 m`` on
    the ring), and a card that masked them would not reproduce it.
    """
    zht = vortex_smt_bathymetry(source["glamt"], source["gphit"])
    nlev = _VORTEX_NLEV
    gdepw_1d = np.arange(nlev + 1, dtype=np.float64) * _VORTEX_DZ_M
    ze3min = _VORTEX_SMT_ZE3MIN_M
    # usrdef_zgr:186-189 (OVERFLOW:209-212).  The downward loop's last write
    # wins, so k_bot is the number of W interfaces that clear the floor.
    k_bot = np.sum(
        gdepw_1d[None, None, :nlev] + ze3min <= zht[..., None], axis=-1)
    shape = zht.shape + (nlev + 1,)
    e3t = np.full(shape, _VORTEX_DZ_M, dtype=np.float64)   # :194-199
    jj, ii = np.nonzero(k_bot > 0)                         # :200-206, IF(ik>0)
    ik = k_bot[jj, ii] - 1
    e3t[jj, ii, ik] = np.minimum(zht[jj, ii], gdepw_1d[ik + 1]) - gdepw_1d[ik]
    e3t[jj, ii, ik + 1] = e3t[jj, ii, ik]

    def min_of_neighbours(a, axis):
        """usrdef_zgr:211-217 / :222-226 -- MIN with the next point.

        THE LAST COLUMN/ROW, and the reason, which differs between the
        faces (round 2's review corrected an earlier, wrong one):

        * ``e3f`` is formed from ``pe3v`` AFTER the hook's
          ``lbc_lnk(..., kfillmode = jpfillcopy)`` on ``pe3u``/``pe3v``
          (vortex_smt_usrdef_zgr.F90:218-219), so its outside neighbour IS a
          copy of the last point and the MIN there is that point.
        * ``e3u``/``e3v`` are formed from ``pe3t``, whose halo is NOT
          jpfillcopy-filled inside the hook (``dom_zgr`` fills it only after
          the hook returns, src/OCE/DOM/domzgr.F90:272-274).  NEMO really
          does MIN against the next T-cell there.  Copying agrees with that
          ONLY because this bathymetry deepens monotonically away from the
          seamount, so the cell just outside the east/north edge is never
          shallower.  It would NOT agree for a bathymetry that shoals at the
          edge, nor on a periodic domain, where NEMO wraps and this copies.
          All five fields are measured bit-for-bit against the run's own
          ``mesh_mask.nc`` by the round-2 geometry gate, which is what the
          claim rests on.
        """
        out = np.empty_like(a)
        if axis == 1:
            out[:, :-1] = np.minimum(a[:, :-1], a[:, 1:])
            out[:, -1] = a[:, -1]
        else:
            out[:-1] = np.minimum(a[:-1], a[1:])
            out[-1] = a[-1]
        return out

    e3u = min_of_neighbours(e3t, 1)
    e3v = min_of_neighbours(e3t, 0)
    e3f = min_of_neighbours(e3v, 1)       # from e3v, not e3u (zgr_zps:1194)
    return zht, k_bot, e3t, e3u, e3v, e3f


def build_vortex_smt_zps_card(
    momentum: str = "flux", rung: str = "smt0"
) -> NEMOTestcaseCard:
    """VORTEX with a Gaussian seamount and z partial bottom cells.

    Identical to :func:`build_vortex_zco_card` at 30 km in every namelist
    value; the ONE thing that differs is the bottom, and everything the
    bottom reaches: the column depth, the bottom level, the partial T-, U-,
    V- and F-cell thicknesses, and -- through ``ht_0`` -- the depth the
    initial state is evaluated on.

    ``rung`` selects the seamount mini-ladder step (decision 93, operator
    note CE).  ``"smt0"`` is the shipped VORTEX vertical-physics block;
    ``"smt1"`` moves ONE module -- namzdf -- to ORCA2 rung 0's values and
    nothing else; ``"smt2"`` is SMT-1 with ONE further module, namdrg, at
    rung 0's linear bottom drag; ``"smt3"`` adds ORCA2 rung 0's namtra_ldf
    block; and ``"smt4"`` adds ORCA2 rung 0's namdyn_ldf block with Decision
    93's mode-20 stand-in. Only the vector deck is carried up the ladder,
    because ORCA2 is vector-invariant.
    """
    if momentum not in ("flux", "vector"):
        raise ValueError(
            f"unknown VORTEX_SMT momentum deck {momentum!r}; expected 'flux' "
            "(ln_dynadv_up3) or 'vector' (ln_dynadv_vec)")
    if rung not in ("smt0", "smt1", "smt2", "smt3", "smt4"):
        raise ValueError(
            f"unknown VORTEX_SMT mini-ladder rung {rung!r}; expected 'smt0' "
            "(the shipped namzdf block), 'smt1' (ORCA2 rung 0's background "
            "mixing and enhanced vertical diffusion), 'smt2' (SMT-1 plus "
            "rung 0's linear bottom drag), or 'smt3' (SMT-2 plus rung 0's "
            "lateral tracer diffusion), or 'smt4' (SMT-3 plus rung 0's "
            "lateral momentum diffusion)")
    if rung in ("smt1", "smt2", "smt3", "smt4") and momentum != "vector":
        raise ValueError(
            "the seamount mini-ladder (decision 93) is carried on the VECTOR "
            "deck only; there is no flux-form SMT-1 card")
    res = _VORTEX_RESOLUTIONS["30km"]
    source = vortex_horizontal_coordinates(res)
    grid = _vortex_grid(source, res)
    wet = _closed_box_mask(res.nj, res.ni)
    wet_np = np.asarray(wet)
    nlev = _VORTEX_NLEV
    native_3d = (res.nj, res.ni, nlev)

    zht, k_bot, e3t_jpk, e3u_jpk, e3v_jpk, e3f_jpk = (
        vortex_smt_partial_cell_geometry(source))
    e3t = e3t_jpk[:, :, :nlev]
    e3u_0 = e3u_jpk[:, :, :nlev]
    e3v_0 = e3v_jpk[:, :, :nlev]
    e3f_0 = e3f_jpk[:, :, :nlev]

    # dom_msk: a cell is wet when it is inside the closed box AND above the
    # bottom level the zps rule chose.
    k_idx = np.arange(nlev)[None, None, :]
    tmask = (wet_np[..., None] > 0.0) & (k_idx < k_bot[..., None])
    tmask = tmask.astype(np.float64)
    umask_3d = tmask * np.concatenate(
        [tmask[:, 1:], np.zeros_like(tmask[:, :1])], axis=1)
    vmask_3d = tmask * np.concatenate(
        [tmask[1:], np.zeros_like(tmask[:1])], axis=0)
    fe3mask = np.asarray(nemo_fe3mask_from_tmask(jnp.asarray(tmask)))
    fmask = fe3mask            # rn_shlat = 0, namelist_cfg:99

    # domain.F90:139-152.
    ht_0 = np.sum(e3t * tmask, axis=-1)
    hu_0 = np.sum(e3u_0 * umask_3d, axis=-1)
    hv_0 = np.sum(e3v_0 * vmask_3d, axis=-1)
    hf_0 = np.sum(
        e3f_0 * vmask_3d * np.roll(vmask_3d, -1, axis=1), axis=-1)

    gdept_1d = (np.arange(nlev, dtype=np.float64) + 0.5) * _VORTEX_DZ_M
    gdepw_1d = np.arange(nlev, dtype=np.float64) * _VORTEX_DZ_M
    area = np.full((res.nj, res.ni), res.dx_m * res.dy_m)
    metric = np.full((res.nj, res.ni), res.dx_m)
    operands = NemoEENBarotropicOperands(
        ff_f=np.asarray(grid.ff_f),
        e3u_0=e3u_0, e3v_0=e3v_0, e3f_0=e3f_0,
        umask=umask_3d, vmask=vmask_3d,
        fmask=fmask, fe3mask=fe3mask,
        hu_0=hu_0, hv_0=hv_0, hf_0=hf_0,
        e1t=metric, e2t=metric, e1u=metric, e2u=metric,
        e1v=metric, e2v=metric, e1f=metric, e2f=metric,
    )
    z_ref = create_z_star_from_thicknesses(
        jnp.full((nlev,), _VORTEX_DZ_M),
        t_depth_ref_m=gdept_1d,
        # domzgr_substitute.h90:71-78: under key_vco_1d3d gdept_0, gdepw_0 and
        # e3w_0 are STILL the 1-D ladder -- the key makes e3t/e3u/e3v/e3f 3-D
        # and nothing else.  This is NEMO's own zps shape, not a shortcut.
        nemo_gdept_0_m=np.broadcast_to(gdept_1d, native_3d),
        nemo_gdepw_0_m=np.broadcast_to(gdepw_1d, native_3d),
        nemo_e3t_0_m=e3t,
        nemo_e3w_0_m=np.broadcast_to(
            np.full((nlev,), _VORTEX_DZ_M), native_3d),
        nemo_hu_0_m=hu_0, nemo_hv_0_m=hv_0,
        nemo_e1e2t_m=area, nemo_e1e2u_m=area, nemo_e1e2v_m=area,
        nemo_e2u_m=metric, nemo_e1v_m=metric,
        nemo_een_barotropic_m=operands,
    )
    z_coord = create_partial_cell_coordinate(
        z_ref, jnp.asarray(np.where(wet_np > 0.0, zht, 0.0)),
        bottom_index_rule="nemo_zps_e3min",
        min_partial_thickness=_VORTEX_SMT_ZE3MIN_M,
    )
    # fix 5 of round 2's review: the card derives the geometry in numpy (the
    # statement-by-statement transcription above) and the shared factory
    # derives bottom_level / h_partial again in JAX from the same bathymetry.
    # Nothing used to pin the two together, so they are pinned here: outside
    # the closed box NEMO's k_bot survives unmasked (see the docstring) while
    # the model's column is dry, which is the only place they may differ.
    _bl = np.asarray(z_coord.bottom_level)
    _wetcol = wet_np > 0.0
    if not np.array_equal(_bl[_wetcol] + 1, k_bot[_wetcol]):
        raise ValueError(
            "VORTEX_SMT: the card's transcribed k_bot and the shared "
            "partial-cell factory's bottom_level disagree")
    if not np.array_equal(np.asarray(z_coord.h_partial)[
            np.asarray(z_coord.is_active)], e3t[np.asarray(
                z_coord.is_active)]):
        raise ValueError(
            "VORTEX_SMT: the card's transcribed e3t and the shared "
            "partial-cell factory's h_partial disagree on a wet cell")

    ssh, temperature, salinity, u, v = vortex_initial_state_fields(
        source, tmask, ht_0=ht_0)
    uu_b, vv_b = _vortex_barotropic_velocity(
        ssh, u, v, tmask, res, e3u_0=e3u_0, e3v_0=e3v_0,
        hu_0=hu_0, hv_0=hv_0)
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord,
        T_water_init_C=0.0, T_deep=0.0, S_uniform=0.0,
        H_max=_VORTEX_H_M,
        land_mask_override=wet,
        H_bathy_override=jnp.asarray(ht_0),
        nemo_prognostic_barotropic_velocity=True,
    )
    zeros_u = np.zeros((res.nj, 1, nlev))
    zeros_v = np.zeros((1, res.ni, nlev))
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(temperature, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.asarray(salinity, dtype=jnp.float64)),
        u=state.u.replace(data=jnp.asarray(
            np.concatenate([zeros_u, u], axis=1), dtype=jnp.float64)),
        v=state.v.replace(data=jnp.asarray(
            np.concatenate([zeros_v, v], axis=0), dtype=jnp.float64)),
        eta=state.eta.replace(data=jnp.asarray(ssh, dtype=jnp.float64)),
        uu_b=state.uu_b.replace(data=jnp.asarray(
            np.concatenate([np.zeros((res.nj, 1)), uu_b], axis=1),
            dtype=jnp.float64)),
        vv_b=state.vv_b.replace(data=jnp.asarray(
            np.concatenate([np.zeros((1, res.ni)), vv_b], axis=0),
            dtype=jnp.float64)),
    )
    model_config = _model_config(
        barotropic_time_filter="nemo_ab3am4",
        nemo_barotropic_filter_alpha=0.07,
        n_barotropic_substeps=48,
        bbl_adv_option=0, bbl_gamma_s=0.0,
        bbl_diffusive_option=0, bbl_aht_m2_s=0.0,
        whole_step_identity=("vortex_flux_up3_een" if momentum == "flux"
                             else "vortex_vector_een_c2"),
        tke_langmuir_evaluation=None,
    )
    # stp2d.F90:177-186 depth-averages the slow forcing with the REFERENCE
    # face thickness and the stored reciprocal, not with the live min-rule
    # thickness; the two differ only over partial cells (round 213).  Stated
    # on the card, explicitly, because it is a statement choice.
    model_config = model_config._replace(
        barotropic=model_config.barotropic._replace(
            # Stated on the seamount card too, where it was first measured,
            # rather than inherited silently from the shared block above.
            barotropic_slow_forcing_depth_evaluation="nemo_literal"))
    if rung in ("smt1", "smt2", "smt3", "smt4"):
        # DECISION 93 (user), rung SMT-1.  ONE namelist module moves to ORCA2
        # rung 0's values; every line is cited to that deck
        # (phase3/orca2_rounds/round83/acquisition/
        #  orca2_rung0_restart_list_10step_a_np2/namelist_cfg):
        #
        #   :417  rn_avm0  = 1.2e-4   background vertical eddy VISCOSITY
        #   :418  rn_avt0  = 1.2e-5   background vertical eddy DIFFUSIVITY
        #   :409  ln_zdfevd = .true.  enhanced vertical diffusion ON
        #   :410  nn_evdm   = 0       evd on the TRACER only, never on avm
        #   :411  rn_evd    = 100.    the coefficient it writes [m2/s]
        #
        # Rung 0 keeps ln_zdfcst with the UNIFORM background (:419 nn_avb=0,
        # :420 nn_havtb=0, :421 ln_zdfcst=.true.), which is what the two
        # scalars below express -- there is no latitude shape and no profile.
        from legoesm.ocean.physics.combined import OceanPhysicsConfig
        from legoesm.ocean.physics.convection.config import (
            EnhancedDiffusionConfig, OceanConvectionConfig,
        )
        from legoesm.ocean.physics.lateral_mixing.config import (
            LateralMixingConfig,
        )
        from legoesm.ocean.physics.surface_forcing.config import (
            SurfaceForcingConfig,
        )
        from legoesm.ocean.physics.bottom_drag.config import BottomDragConfig
        from legoesm.ocean.physics.vertical_mixing.config import (
            VerticalMixingConfig,
        )
        model_config = model_config._replace(
            A_v=_SMT1_RN_AVM0, K_v=_SMT1_RN_AVT0,
            physics=OceanPhysicsConfig(
                # ln_zdfcst with a uniform background is NOT a closure: it is
                # the two scalars above, which the implicit solve already
                # carries as A_v / K_v.  Selecting a closure here would run a
                # second one.
                vertical_mixing=VerticalMixingConfig(scheme="none"),
                # Every other namzdf / namtra_ldf / namdyn_ldf / namdrg /
                # namsbc switch on this deck is OFF, and each is stated
                # rather than inherited (ln_traldf_OFF, ln_dynldf_OFF,
                # ln_drg_OFF, ln_usr writing zeros, ln_traqsr=.false.).
                lateral_mixing=LateralMixingConfig(scheme="none"),
                surface_forcing=SurfaceForcingConfig(scheme="none"),
                bottom_drag=BottomDragConfig(scheme="none"),
                shortwave_penetration=None,
                mle=None,
                constants=NEMO_CONSTANTS_CONFIG,
                convection=OceanConvectionConfig(
                    scheme="enhanced_diffusion",
                    enhanced_diffusion=EnhancedDiffusionConfig(
                        # zdfevd.F90:94  p_avt = rn_evd * wmask
                        K_conv=_SMT1_RN_EVD,
                        # zdfevd.F90:106  nn_evdm == 1 guards the MOMENTUM
                        # arm; rung 0 sets nn_evdm = 0, so the viscosity is
                        # never touched and the convective one is zero.
                        nu_conv=0.0,
                        # The stable branch contributes nothing of its own:
                        # the background is the namelist pair above.
                        K_bg=0.0, nu_bg=0.0,
                        smooth_transition=False,
                        # zdfevd.F90:93  MIN( rn2, rn2b ) <= -1.e-12
                        n2_threshold=-1.0e-12,
                        two_level_trigger=True,
                        # The S-EOS of this deck (decision 69), not the
                        # campaign TEOS-10: the trigger must see the same
                        # fluid the rest of the card runs.
                        n2_mode="nemo_bn2",
                        n2_eos_form="seos",
                        # zdfevd.f90:107-110 REPLACES the assembled avt by
                        # rn_evd where the trigger fires; zdfphy.f90:359
                        # runs it AFTER the background copy at :348-351, so
                        # the fired interfaces carry rn_evd ALONE and not
                        # rn_evd + rn_avt0.  nn_evdm = 0 (rung-0
                        # namelist_cfg:410) is the nu_conv = 0 above:
                        # zdfevd.f90:121 leaves avm untouched.
                        evd_composition="nemo_replace",
                    ),
                ),
            ),
        )
    if rung in ("smt2", "smt3", "smt4"):
        # DECISION 93 (user), rung SMT-2: ORCA2 rung 0's LINEAR BOTTOM DRAG,
        # the second module of the mini-ladder.  The deck writes one line,
        # &namdrg ln_lin = .true. (rung-0 namelist_cfg:270), and takes every
        # companion from the reference namelist -- which is what rung 0 does
        # too, so the resolved set is rung 0's and nothing here is a choice:
        #
        #   ln_drg_OFF   = .false.   namelist_ref:812   (rung 0 leaves unset)
        #   ln_non_lin   = .false.   namelist_ref:814
        #   ln_loglayer  = .false.   namelist_ref:815
        #   ln_drgimp    = .true.    namelist_ref:817   -> implicit, in the
        #                                                 tridiagonal diagonal
        #   rn_Cd0       = 1.e-3     namelist_ref:834   (&namdrg_bot)
        #   rn_Uc0       = 0.4       namelist_ref:835
        #   ln_boost     = .false.   namelist_ref:839   -> zmsk_boost == ssmask
        #
        # zdfdrg.f90's np_lin branch stores the coefficient ONCE
        # (`l_zdfdrg = .FALSE.`): rCd0_bot = rn_Cd0 * ssmask and then
        # rCdU_bot = - rCd0_bot * rn_Uc0.  It never reads the velocity, which
        # is the whole difference from GYRE's np_non_lin.
        #
        # ln_drgimp = .true. with ln_dynspg_ts = .true. is ONE composition in
        # NEMO and is selected here as one, exactly as the GYRE card selects
        # it: the frozen rCdU_bot in the external-mode substeps
        # (dynspg_ts.f90:1245-1246, :1271-1272), the baroclinic residual
        # correction (dynzdf.f90:160-169), and the bottom-cell implicit
        # diagonal over PARTIAL cells (dynzdf.f90:306, :473 -- divisor
        # e3u_3d(iku)*(1+r3u(Kaa)*umask(iku)) at iku = mbku).
        model_config = _nemo_linear_bottom_drag(model_config)
    if rung in ("smt3", "smt4"):
        # DECISION 93 (user), rung SMT-3: ORCA2 rung 0's namtra_ldf block.
        # The deck selects laplacian standard isoneutral diffusion with MSC,
        # coefficient mode 20, rn_Ud=0.018 m/s and rn_Ld=200 km.  On this
        # uniform 30-km mesh mode 20 evaluates an equatorial coefficient of
        # 0.5*rn_Ud*MAX(e1u,e2u)=270 m2/s; the production operator evaluates
        # the face coefficient from the metric and rn_Ud rather than relying
        # on that derived scalar.
        model_config = model_config._replace(
            K_h=0.0,
            gm_redi=_orca2_isoneutral_gm_redi(
                0.5 * _SMT3_RN_UD * res.dx_m),
        )
    if rung == "smt4":
        # DECISION 93: div-rot, level Laplacian momentum diffusion with
        # nn_ahm_ijk_t=20, rn_Uv=0.1 m/s, rn_Lv=10 km and rn_ahm_b=0.
        # Mode 20 consumes rn_Uv and the live metric; rn_Lv remains explicit
        # because it is part of the resolved deck even though this arm does
        # not consume it (compiled ldfdyn.f90:311/:342-346).
        model_config = model_config._replace(
            lateral_viscosity=model_config.lateral_viscosity._replace(
                A_h=0.5 * _SMT4_RN_UV * res.dx_m,
                A_h_lat_scaling=False,
                A_h_floor=0.0,
                B_h=0.0,
                C_smag=0.0,
                C_smag_lap=0.0,
                C_leith=0.0,
            ),
            lateral_viscosity_operator="nemo_div_curl",
            lateral_viscosity_mask_levels="surface",
            lateral_viscosity_e3_weighting="nemo_e3",
            lateral_viscosity_coefficient_source="nemo_ldf_c2d",
            lateral_side_bc="free_slip",
        )
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=wet,
        initial_state=state,
    )
    if rung == "smt4":
        case_name = "VORTEX_SMT4_VEC-zps"
    elif rung == "smt3":
        case_name = "VORTEX_SMT3_VEC-zps"
    elif rung == "smt2":
        case_name = "VORTEX_SMT2_VEC-zps"
    elif rung == "smt1":
        case_name = "VORTEX_SMT1_VEC-zps"
    elif momentum == "flux":
        case_name = "VORTEX_SMT-zps"
    else:
        case_name = "VORTEX_SMT_VEC-zps"
    card = NEMOTestcaseCard(
        case_name,
        recipe, res.dt_s, res.n_steps, 1, 0, 0, 0.0, 0.0,
        unmeasured_features=VORTEX_UNMEASURED,
    )
    validate_nemo_testcase_card(card)
    return card


# --- TSUNAMI (NEMO 5.0.2 tests/TSUNAMI): the RK3 build, lane round 2 ---
# Every value below is the RESOLVED namelist (EXPREF/namelist_cfg over
# cfgs/SHARED/namelist_ref) or a usrdef formula, cited where it is read.
# The card is selected only by calling build_tsunami_zco_card; it is NOT in
# build_nemo_testcase_card's dispatch, so no existing gate or card can reach it.
#
# THE STEP PROGRAM (DECISION 100).  The card reproduces TSUNAMI built WITH
# key_RK3, a documented deviation from cpp_TSUNAMI.fcm (TSUNAMI_DEVIATIONS).
# nemogcm.F90:166 then calls the case's own MY_SRC/stprk3.F90:
#   sbc (:98) -> stp_2D (:107) -> stp_RK3_stg 1, 2, 3 (:113, :118, :123)
#   -> swap (:125) -> ssh(Naa) = 2 ssh(Nbb) - ssh(Naa) (:129) -> dia_wri
# with NO zdf_phy, eos_rab/bn2, ldf_slp or ldf coefficient updates (cut from
# the case's copy).  eos IS called (stp2d.F90:127, stprk3_stg.F90:322), and
# dyn_ldf/tra_ldf are called with their OFF operators (:400, :586).  The stages are src/OCE/stprk3_stg.F90, not overridden, under
# n_baro_upd = np_HYB (:44) and ln_dynadv_vec = .false.: flux-form stage
# stepping weighted by (1 + r3u/r3v) (:373-378), dyn_hpg + EEN dyn_vor at
# stages 2-3 (:324, :327), dyn_zdf at stage 3 (:430), the barotropic
# correction every stage (:439-446), and T/S stepped every stage with NO
# advection trend (:546-554; traadv.F90 np_NO_adv has no CASE).  The card's
# carrier is the shared VORTEX flux-form EEN RK3 identity; what it lacks is
# declared in TSUNAMI_UNMEASURED (empty since round 5).


class TsunamiResolvedNamelist(NamedTuple):
    """The resolved TSUNAMI switch set, every one stated (none defaulted)."""

    # &namusr_def, namelist_cfg:19-29 (read at usrdef_nam.F90:74)
    rn_domszx_km: float = 2000.0
    rn_domszy_km: float = 2000.0
    rn_domszz_m: float = 100.0
    rn_dx_km: float = 10.0
    rn_dy_km: float = 10.0
    rn_0xratio: float = 0.2
    rn_0yratio: float = 0.4
    nn_fcase: int = 0
    rn_ppgphi0_deg: float = 38.5
    ln_Iperio: bool = True
    ln_Jperio: bool = True
    # &namrun namelist_cfg:40-43, &namdom :48
    nn_it000: int = 1
    nn_itend: int = 100
    rn_Dt_s: float = 1000.0
    ln_rstart: bool = False
    # the BUILT keys: cpp_TSUNAMI.fcm's key_qco key_vco_1d plus key_RK3
    # (TSUNAMI_DEVIATIONS); key_xios is dropped by the acquisition toolchain
    key_RK3: bool = True
    key_qco: bool = True
    key_vco_1d: bool = True
    # RK3 stage program selectors: n_baro_upd is a module constant
    # (stprk3_stg.F90:44), the two flags are namelist_ref's
    n_baro_upd: str = "np_HYB"
    ln_dynadv_vec: bool = False
    ln_shuman: bool = False
    # &namdyn_spg namelist_cfg:163 + namelist_ref
    ln_dynspg_ts: bool = True
    ln_bt_fw: bool = True
    nn_bt_flt: int = 1
    rn_bt_alpha: float = 0.0
    ln_bt_auto: bool = True
    rn_bt_cmax: float = 0.8
    nn_e_resolved: int = 6        # dynspg_ts.F90:1240 CEILING(rn_Dt/rn_bt_cmax*zcmax)
    # &namdyn_vor namelist_cfg:153 + namelist_ref nn_e3f_typ
    ln_dynvor_een: bool = True
    nn_e3f_typ: int = 0
    # the deck's remaining selections; the RK3 stages read each of them
    ln_dynadv_OFF: bool = True
    ln_traadv_OFF: bool = True
    ln_traldf_OFF: bool = True
    ln_dynldf_OFF: bool = True
    ln_hpg_sco: bool = True
    ln_zdfcst: bool = True
    rn_avm0_m2_s: float = 1.2e-4
    rn_avt0_m2_s: float = 1.2e-5
    ln_zad_Aimp: bool = False
    rn_shlat: float = 0.0
    ln_drg_OFF: bool = True
    ln_seos: bool = True
    ln_usr_sbc: bool = True
    nn_fsbc: int = 1
    # &nammpp nn_hls from namelist_ref (enters no formula: dom_hgr's lbc_lnk
    # wraps glamt/gphit periodically before usr_def_istate_ssh reads them)
    nn_hls: int = 2
    # selectors dyn_spg_ts reads on the executed path (dynspg_ts.F90:373-446,
    # 512-525, 601-692, 781-849); namelist_ref, not overridden by the deck
    ln_dynvor_msk: bool = False
    ln_apr_dyn: bool = False
    ln_rnf: bool = False
    ln_isf: bool = False
    ln_sdw: bool = False
    ln_bdy: bool = False
    ln_tide: bool = False
    ln_tide_pot: bool = False
    ln_wd_dl: bool = False
    ln_wd_dl_bc: bool = False
    ln_sshinc: bool = False
    ln_asmiau: bool = False
    # selectors the RK3 stages read (stprk3_stg.F90:246, :585-599);
    # namelist_ref, not overridden by the deck
    ln_tile: bool = False
    ln_traqsr: bool = False
    ln_trabbc: bool = False
    ln_trabbl: bool = False
    ln_tradmp: bool = False
    ln_zdfosm: bool = False
    ln_zdfnpc: bool = False
    ln_zdfmfc: bool = False


TSUNAMI_NAMELIST = TsunamiResolvedNamelist()
# (field, shipped value, built value, authority).  DECISION 100, user,
# 2026-10-08: build and score TSUNAMI on NEMO's RK3 program.
TSUNAMI_DEVIATIONS: tuple[tuple[str, bool, bool, str], ...] = (
    ("key_RK3", False, True, "DECISION 100"),
)
# the card carries none of these forcings/limiters/increments
_TSUNAMI_ABSENT_SPG_TERMS = (
    "ln_dynvor_msk", "ln_apr_dyn", "ln_rnf", "ln_isf", "ln_sdw", "ln_bdy",
    "ln_tide", "ln_tide_pot", "ln_wd_dl", "ln_wd_dl_bc", "ln_sshinc",
    "ln_asmiau", "ln_tile", "ln_traqsr", "ln_trabbc", "ln_trabbl",
    "ln_tradmp", "ln_zdfosm", "ln_zdfnpc", "ln_zdfmfc",
)

_TSUNAMI_NLEV = 1                    # jpkm1 (usrdef_nam.F90:98 kpk = 2)
_TSUNAMI_H_M = TSUNAMI_NAMELIST.rn_domszz_m

# nameos: namelist_cfg:121 selects ln_seos and sets NO coefficient, so every
# one is namelist_ref's.  The RK3 program evaluates density for dyn_hpg in
# stp_2D and at stages 2-3 (stp2d.F90:127, stprk3_stg.F90:322).
_TSUNAMI_SEOS = NemoSEOSConfig(
    rho0=float(NEMO_CONSTANTS_CONFIG.rho_0),
    a0=1.6550e-1, b0=7.6554e-1, lambda1=5.9520e-2, lambda2=7.4914e-4,
    mu1=1.4970e-4, mu2=1.1090e-5, nu=2.4341e-3, T0=10.0, S0=35.0,
)

# B1/B2 (the leapfrog program and its lagged metric) are void under
# DECISION 100.  B3 is card data (j_periodic).  B5 is proven at rest
# (test_nemo_tsunami_card); its NEMO comparison waits for the record.
TSUNAMI_UNMEASURED: tuple[str, ...] = (
    # B4 (the NEMO-literal barotropic arms across both open periodic seams)
    # and B4j (the j-periodic step) are measured against NEMO's 100-step
    # record at the floor (round 5); B6/B7 are card selections (round 4).
)


def tsunami_horizontal_coordinates() -> dict[str, np.ndarray]:
    """Transcribe ``tests/TSUNAMI/MY_SRC/usrdef_hgr.F90:79-122``.

    Positions in KILOMETRES, as the source writes them.  ``mig(ji,0)`` is the
    1-based global interior index, so the 0-based ``i`` gives
    ``zti = (i + 1) - ii0``.
    """
    nl = TSUNAMI_NAMELIST
    ni = _vortex_nint(nl.rn_domszx_km / nl.rn_dx_km) + 1   # usrdef_nam.F90:92
    nj = _vortex_nint(nl.rn_domszy_km / nl.rn_dy_km) + 1   # usrdef_nam.F90:93
    ii0 = _vortex_nint(float(ni) * nl.rn_0xratio)          # usrdef_hgr.F90:79
    ij0 = _vortex_nint(float(nj) * nl.rn_0yratio)          # usrdef_hgr.F90:80
    zti = np.arange(1, ni + 1, dtype=np.float64) - ii0     # :90
    ztj = np.arange(1, nj + 1, dtype=np.float64) - ij0     # :91
    lam_t = nl.rn_dx_km * zti                              # :93
    lam_u = nl.rn_dx_km * (zti + 0.5)                      # :94
    phi_t = nl.rn_dy_km * ztj                              # :98
    phi_v = nl.rn_dy_km * (ztj + 0.5)                      # :99
    shape = (nj, ni)
    glamt = np.broadcast_to(lam_t[None, :], shape).copy()
    glamu = np.broadcast_to(lam_u[None, :], shape).copy()
    gphit = np.broadcast_to(phi_t[:, None], shape).copy()
    gphiv = np.broadcast_to(phi_v[:, None], shape).copy()
    # :120-123, nn_fcase = 0: an f-plane, f0 = 2*omega*SIN(rad*rn_ppgphi0).
    if nl.nn_fcase != 0:
        raise ValueError("TSUNAMI card transcribes nn_fcase = 0 only")
    rad = math.pi / 180.0                                  # phycst.F90 rad
    f0 = 2.0 * float(NEMO_CONSTANTS_CONFIG.Omega) * math.sin(
        rad * nl.rn_ppgphi0_deg)
    return {
        "ni": ni, "nj": nj, "ii0": ii0, "ij0": ij0,
        "glamt": glamt, "glamu": glamu, "glamv": glamt.copy(),
        "glamf": glamu.copy(),
        "gphit": gphit, "gphiu": gphit.copy(), "gphiv": gphiv,
        "gphif": gphiv.copy(),
        "ff_t": np.full(shape, f0), "ff_f": np.full(shape, f0), "f0": f0,
    }


def tsunami_initial_ssh(glamt_km: np.ndarray, gphit_km: np.ndarray) -> np.ndarray:
    """Transcribe ``usr_def_istate_ssh`` (usrdef_istate.F90:93-101).

    ``dom_hgr`` wraps ``glamt``/``gphit`` periodically before this routine
    runs (domhgr.F90:114), so ``MAXVAL`` over the halo-inclusive array is the
    interior maximum.  ``0.1`` is double under ``-fdefault-real-8``.
    """
    glamt_km = np.asarray(glamt_km, dtype=np.float64)
    gphit_km = np.asarray(gphit_km, dtype=np.float64)
    zdist = np.sqrt(glamt_km * glamt_km + gphit_km * gphit_km)   # :94
    zmax = np.max(zdist) / 20.0                                  # :96
    ssh = np.zeros_like(zdist)                                   # :99
    inside = zdist <= zmax                                       # :101
    ssh[inside] = 0.1 * np.cos(zdist[inside] / zmax * math.pi * 0.5)
    return ssh


def build_tsunami_zco_card() -> NEMOTestcaseCard:
    """TSUNAMI: doubly periodic 201x201 f-plane, one 100 m z level.

    Geometry from usrdef_nam/hgr/zgr, initial state from usrdef_istate, zero
    forcing (usrdef_sbc.F90:60-68).  Execution-ready since round 5
    (``TSUNAMI_UNMEASURED`` is empty).
    """
    nl = TSUNAMI_NAMELIST
    src = tsunami_horizontal_coordinates()
    ni, nj = src["ni"], src["nj"]
    dx_m, dy_m = nl.rn_dx_km * 1.e3, nl.rn_dy_km * 1.e3     # usrdef_hgr.F90:106-109
    grid = create_beta_plane_cgrid_geometry(
        nj, ni, dx_m=dx_m, dy_m=dy_m, f0=src["f0"], beta=0.0,
        x_origin_m=float(src["glamt"][0, 0]) * 1.e3 - 0.5 * dx_m,
        y_origin_m=float(src["gphit"][0, 0]) * 1.e3 - 0.5 * dy_m,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        cartesian_pseudo_lat=True, dtype=jnp.float64,
    )
    grid = grid._replace(
        f_T=jnp.asarray(src["ff_t"], dtype=jnp.float64),
        f_u=jnp.full((nj, ni + 1), src["f0"], dtype=jnp.float64),
        f_v=jnp.full((nj + 1, ni), src["f0"], dtype=jnp.float64),
        ff_f=jnp.asarray(src["ff_f"], dtype=jnp.float64),
    )
    # usrdef_zgr.F90:187-189: k_top = 1, k_bot = jpkm1 EVERYWHERE -- no land
    # ring; periodicity (not walls) closes the box.
    wet = jnp.ones((nj, ni), dtype=jnp.float64)
    native_3d = (nj, ni, _TSUNAMI_NLEV)
    # usrdef_zgr.F90:128-154 with depth_e3.F90:68-73,125-130: zd = 100/1,
    # gdepw_1d = (0, 100), gdept_1d = (50, 150), e3t_1d = e3w_1d = (100, 100)
    # exactly, unchanged by the e3->depth round trip.  key_vco_1d makes every
    # e3*_0 the 1-D ladder (domzgr_substitute.h90:72-91); key_qco stretches it
    # by (1 + r3*) at run time (:126-140).  Record jpk is the dummy bottom.
    zd = nl.rn_domszz_m / float(_TSUNAMI_NLEV)
    thickness = np.full(native_3d, zd)
    gdept_1d = np.array([0.5 * zd])
    gdepw_1d = np.array([0.0])
    ones2 = np.ones((nj, ni))
    ones3 = np.ones(native_3d)
    area = np.full((nj, ni), dx_m * dy_m)
    metric_x = np.full((nj, ni), dx_m)
    metric_y = np.full((nj, ni), dy_m)
    operands = NemoEENBarotropicOperands(
        ff_f=np.asarray(grid.ff_f),
        e3u_0=thickness, e3v_0=thickness, e3f_0=thickness,
        # all-wet periodic box: every face and vertex mask is 1, and
        # rn_shlat = 0 (namelist_cfg:90) has no coast to act on
        umask=ones3, vmask=ones3, fmask=ones3, fe3mask=ones3,
        hu_0=_TSUNAMI_H_M * ones2, hv_0=_TSUNAMI_H_M * ones2,
        hf_0=_TSUNAMI_H_M * ones2,
        e1t=metric_x, e2t=metric_y, e1u=metric_x, e2u=metric_y,
        e1v=metric_x, e2v=metric_y, e1f=metric_x, e2f=metric_y,
    )
    z_ref = create_z_star_from_thicknesses(
        jnp.full((_TSUNAMI_NLEV,), zd),
        t_depth_ref_m=gdept_1d,
        nemo_gdept_0_m=np.broadcast_to(gdept_1d, native_3d),
        nemo_gdepw_0_m=np.broadcast_to(gdepw_1d, native_3d),
        nemo_e3t_0_m=thickness,
        nemo_e3w_0_m=thickness,
        nemo_hu_0_m=_TSUNAMI_H_M * ones2,
        nemo_hv_0_m=_TSUNAMI_H_M * ones2,
        nemo_e1e2t_m=area, nemo_e1e2u_m=area, nemo_e1e2v_m=area,
        nemo_e2u_m=metric_y, nemo_e1v_m=metric_x,
        nemo_een_barotropic_m=operands,
        allow_single_level=True,   # jpkm1 = 1 (usrdef_nam.F90:98)
    )
    z_coord = create_full_step_coordinate(
        z_ref, jnp.full((nj, ni), _TSUNAMI_NLEV - 1))
    ssh = tsunami_initial_ssh(src["glamt"], src["gphit"])
    # ln_Jperio: the j-seam v-faces are wet faces (lbclnk.f90:1868), so the
    # face masks are built under the y-wrap the step runs in.
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord,
        T_water_init_C=0.0, T_deep=0.0, S_uniform=0.0,
        H_max=_TSUNAMI_H_M,
        land_mask_override=wet,
        H_bathy_override=wet * _TSUNAMI_H_M,
        nemo_prognostic_barotropic_velocity=True,
        meridionally_periodic=nl.ln_Jperio,
    )
    # usrdef_istate.F90:65-68: T = 20, S = 30, u = v = 0; istate.F90 then
    # builds uu_b/vv_b from u = v = 0, i.e. exactly zero.
    state = state._replace(
        T=state.T.replace(data=jnp.full(native_3d, 20.0, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.full(native_3d, 30.0, dtype=jnp.float64)),
        u=state.u.replace(data=jnp.zeros((nj, ni + 1, _TSUNAMI_NLEV), dtype=jnp.float64)),
        v=state.v.replace(data=jnp.zeros((nj + 1, ni, _TSUNAMI_NLEV), dtype=jnp.float64)),
        eta=state.eta.replace(data=jnp.asarray(ssh, dtype=jnp.float64)),
        uu_b=state.uu_b.replace(data=jnp.zeros((nj, ni + 1), dtype=jnp.float64)),
        vv_b=state.vv_b.replace(data=jnp.zeros((nj + 1, ni), dtype=jnp.float64)),
    )
    n_e = _resolved_auto_substeps(grid, np.asarray(wet) * _TSUNAMI_H_M, nl.rn_Dt_s)
    if n_e != nl.nn_e_resolved:
        raise ValueError(
            f"TSUNAMI ln_bt_auto resolves nn_e = {n_e}, card states "
            f"{nl.nn_e_resolved}")
    # Carrier: the shared VORTEX flux-form EEN RK3 identity (the same stage
    # program, EEN dyn_vor/dyn_cor_2D, hpg_sco, zdfcst) with advection OFF.
    base = _model_config(
        barotropic_time_filter="nemo_boxcar1_ab3",   # nn_bt_flt = 1, ln_bt_fw = T
        n_barotropic_substeps=nl.nn_e_resolved,
        nemo_barotropic_filter_alpha=nl.rn_bt_alpha,
        bbl_adv_option=0, bbl_gamma_s=0.0,
        bbl_diffusive_option=0, bbl_aht_m2_s=0.0,
        whole_step_identity="vortex_flux_up3_een",
        tke_langmuir_evaluation=None,
    )
    model_config = base._replace(
        # DECISION 101: stp_2D's eos takes the live depth
        # gdept_1d*(1+r3t) (eosbn2.f90:361; stp2d.f90:137), and rn_mu1/mu2
        # are nonzero here, unlike VORTEX.
        eos="nemo_seos", eos_nemo_seos=_TSUNAMI_SEOS, eos_depth="geometric",
        adaptive_implicit_vertadv=nl.ln_zad_Aimp,
        # ln_dynadv_OFF -> np_LIN_dyn (dynadv.f90:185): no dyn_adv in stp_2D
        # (stp2d.f90:176) or at any stage (stprk3_stg.f90:316, :334).
        momentum_flux_scheme="none", vertical_momentum_scheme="none",
        # ln_traadv_OFF -> np_NO_adv (traadv.f90:444): T/S only take the
        # (1+r3t) ratio at stages 1-2 (stprk3_stg.f90:503-505).
        tracer_advection="none",
        K_h=0.0,                                  # ln_traldf_OFF
        A_v=nl.rn_avm0_m2_s, K_v=nl.rn_avt0_m2_s,  # ln_zdfcst, namelist_ref
        lateral_viscosity=base.lateral_viscosity._replace(A_h=0.0),  # ln_dynldf_OFF
        bottom_drag=base.bottom_drag._replace(bottom_drag_r=0.0),    # ln_drg_OFF
        # ln_Jperio (namelist_cfg:29): the step traces inside the y-wrap.
        meridionally_periodic=nl.ln_Jperio,
    )
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=model_config.physics,
        grid=grid, z_coord=z_coord, land_mask=wet, initial_state=state,
    )
    card = NEMOTestcaseCard(
        "TSUNAMI-zco", recipe, nl.rn_Dt_s, nl.nn_itend, 1, 0, 0, 0.0, 0.0,
        unmeasured_features=TSUNAMI_UNMEASURED,
        j_periodic=nl.ln_Jperio,
    )
    validate_nemo_testcase_card(card)
    return card


def _validate_tsunami_card(card: NEMOTestcaseCard) -> None:
    """TSUNAMI's own validator branch; refuses any drift from the deck."""
    nl = TSUNAMI_NAMELIST
    cfg = card.recipe.model_config
    if card.unmeasured_features != TSUNAMI_UNMEASURED:
        raise ValueError("TSUNAMI-zco must declare exactly TSUNAMI_UNMEASURED")
    if card.j_periodic is not nl.ln_Jperio:
        raise ValueError("TSUNAMI-zco j_periodic must be the deck's ln_Jperio")
    if not (nl.key_RK3 and nl.n_baro_upd == "np_HYB" and not nl.ln_dynadv_vec
            and not nl.ln_shuman):
        raise ValueError("TSUNAMI-zco transcribes the RK3 HYB flux-form stages")
    on = [k for k in _TSUNAMI_ABSENT_SPG_TERMS if getattr(nl, k)]
    if on:
        raise ValueError(f"TSUNAMI-zco carries no term for {on}")
    if (card.dt_s, card.n_steps) != (nl.rn_Dt_s, nl.nn_itend):
        raise ValueError("TSUNAMI-zco rn_Dt/nn_itend disagree with the deck")
    if (card.recipe.initial_state.uu_b is None
            or card.recipe.initial_state.vv_b is None):
        raise ValueError("TSUNAMI-zco requires the prognostic uu_b/vv_b pair")
    got = (cfg.barotropic.barotropic_time_filter,
           cfg.barotropic.n_barotropic_substeps)
    if got != ("nemo_boxcar1_ab3", nl.nn_e_resolved):
        raise ValueError(f"TSUNAMI-zco barotropic filter/substeps {got!r}")
    if cfg.eos != "nemo_seos" or cfg.eos_nemo_seos != _TSUNAMI_SEOS:
        raise ValueError("TSUNAMI-zco requires namelist_ref's S-EOS set")
    if (cfg.lateral_viscosity.A_h, cfg.K_h,
            cfg.bottom_drag.bottom_drag_r) != (0.0, 0.0, 0.0):
        raise ValueError("TSUNAMI-zco has no lateral mixing and no drag")
    if (cfg.A_v, cfg.K_v) != (nl.rn_avm0_m2_s, nl.rn_avt0_m2_s):
        raise ValueError("TSUNAMI-zco zdfcst coefficients disagree")
    if cfg.adaptive_implicit_vertadv:
        raise ValueError("TSUNAMI-zco resolves ln_zad_Aimp = .false.")
    if cfg.eos_depth != "geometric":
        raise ValueError("TSUNAMI-zco eos takes the live depth (DECISION 101)")
    got = (cfg.momentum_advection, cfg.momentum_flux_scheme,
           cfg.vertical_momentum_scheme, cfg.tracer_advection)
    if got != ("flux_form", "none", "none", "none"):
        raise ValueError(
            f"TSUNAMI-zco runs ln_dynadv_OFF and ln_traadv_OFF; got {got!r}")
    if cfg.barotropic.barotropic_coriolis != "een_metric":
        raise ValueError("TSUNAMI-zco requires the EEN barotropic Coriolis")
    if not np.all(np.asarray(card.recipe.land_mask) == 1.0):
        raise ValueError("TSUNAMI-zco is fully wet (usrdef_zgr.F90:187-189)")
    f0 = tsunami_horizontal_coordinates()["f0"]
    for name in ("f_T", "f_u", "f_v", "ff_f"):
        if not np.all(np.asarray(getattr(card.recipe.grid, name)) == f0):
            raise ValueError(f"TSUNAMI-zco {name} is not the f-plane f0")


def validate_nemo_testcase_card(card: NEMOTestcaseCard) -> None:
    """Reject any card composition not exercised by its named oracle run."""
    if card.transcendentals != "libm":
        raise ValueError(
            f"{card.case} requires scalar-libm certification transcendentals, "
            f"got {card.transcendentals!r}"
        )
    if card.recipe.model_config.meridionally_periodic is not card.j_periodic:
        raise ValueError(
            f"{card.case}: model_config.meridionally_periodic must equal the "
            f"card's j_periodic ({card.j_periodic})")
    if card.case == "TSUNAMI-zco":
        _validate_tsunami_card(card)
        return
    gyre_count = 50
    if card.case == "GYRE-zco":
        if not isinstance(card.resolved_namelist, GyreResolvedNamelist):
            raise ValueError("GYRE-zco requires its complete resolved namelist")
        validate_gyre_namelist(card.resolved_namelist)
        gyre_count = _resolved_auto_substeps(
            card.recipe.grid,
            card.recipe.initial_state.H_bathy.data,
            card.dt_s,
        )
    expected = {
        "LOCK_EXCHANGE-zco": ("nemo_ab3am4", 1, 0, 0.0, 0, 0.0),
        "OVERFLOW-zps": ("nemo_boxcar1_ab3", 3, 2, 20.0, 0, 1000.0),
        "GYRE-zco": ("nemo_ab3am4", gyre_count, 0, 0.0, 0, 0.0),
        "ORCA2-zps": ("nemo_ab3am4", 65, 0, 10.0, 1, 1000.0),  # rn_gambbl = 10 (record ocean.output:1266; inert, nn_bbl_adv = 0)
        "VORTEX-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        # The vector-EEN deck differs from the flux deck only in the momentum
        # scheme set, so every row this table checks is the same row.
        "VORTEX_VEC-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        # Decision 74's refined rungs.  nn_e = 48 is UNCHANGED by NEMO's own
        # child namelist (1_namelist_cfg:222), so the barotropic substep count
        # is the same row at every resolution -- it does not follow rn_Dt.
        "VORTEX-15km-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX_VEC-15km-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX-10km-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        # Decision 88's seamount pair: the SAME 30 km deck, so the SAME row.
        "VORTEX_SMT-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX_SMT_VEC-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        # Decision 93's mini-ladder rung 1: the SAME deck with namzdf moved
        # to ORCA2 rung 0, so every row this table checks is the same row.
        "VORTEX_SMT1_VEC-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        # Rung 2 adds namdrg's linear bottom drag; the barotropic filter,
        # substep count and BBL block are untouched, so the same row again.
        "VORTEX_SMT2_VEC-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX_SMT3_VEC-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX_SMT4_VEC-zps": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
        "VORTEX_VEC-10km-zco": ("nemo_ab3am4", 48, 0, 0.0, 0, 0.0),
    }
    if card.case not in expected:
        raise ValueError(f"unknown NEMO testcase card {card.case!r}")
    expected_filter_alpha = {
        "LOCK_EXCHANGE-zco": 0.07,
        "OVERFLOW-zps": 0.0,
        "GYRE-zco": 0.07,
        "ORCA2-zps": 0.09,
        "VORTEX-zco": 0.07,
        "VORTEX_VEC-zco": 0.07,
        "VORTEX-15km-zco": 0.07,
        "VORTEX_VEC-15km-zco": 0.07,
        "VORTEX-10km-zco": 0.07,
        "VORTEX_VEC-10km-zco": 0.07,
        "VORTEX_SMT-zps": 0.07,
        "VORTEX_SMT_VEC-zps": 0.07,
        "VORTEX_SMT1_VEC-zps": 0.07,
        "VORTEX_SMT2_VEC-zps": 0.07,
        "VORTEX_SMT3_VEC-zps": 0.07,
        "VORTEX_SMT4_VEC-zps": 0.07,
    }
    if set(expected_filter_alpha) != set(expected):
        raise ValueError("NEMO testcase filter-alpha registry is incomplete")
    cfg = card.recipe.model_config
    if (card.recipe.initial_state.uu_b is None
            or card.recipe.initial_state.vv_b is None):
        raise ValueError(
            f"{card.case} requires NEMO's prognostic uu_b/vv_b state pair")
    filt, count, bbl_option, gamma, diffusive, aht = expected[card.case]
    actual = (
        cfg.barotropic.barotropic_time_filter,
        cfg.barotropic.n_barotropic_substeps,
        cfg.bbl_adv_option,
        cfg.bbl_gamma_s,
        cfg.bbl_diffusive_option,
        cfg.bbl_aht_m2_s,
    )
    if actual != (filt, count, bbl_option, gamma, diffusive, aht):
        raise ValueError(
            f"{card.case} filter/substep/BBL composition {actual!r} does not "
            f"match the executed oracle "
            f"{(filt, count, bbl_option, gamma, diffusive, aht)!r}")
    filter_alpha = cfg.barotropic.nemo_barotropic_filter_alpha
    if filter_alpha is None:
        raise ValueError(
            f"{card.case} must state its deck's rn_bt_alpha; no library "
            "default is permitted")
    if filter_alpha != expected_filter_alpha[card.case]:
        raise ValueError(
            f"{card.case} rn_bt_alpha={filter_alpha!r} does not match the "
            f"executed deck value {expected_filter_alpha[card.case]!r}")
    if ((card.bbl_adv_option, card.bbl_gamma_s,
         card.bbl_diffusive_option, card.bbl_aht_m2_s)
            != (bbl_option, gamma, diffusive, aht)):
        raise ValueError(f"{card.case} card BBL metadata disagrees with config")
    required = {
        "barotropic_face_depth": "nemo_ssh_avg",
        "barotropic_continuity_evaluation": "nemo_literal",
        "barotropic_transport_accumulation_evaluation": "nemo_literal",
        "barotropic_seed_face_depth": "nemo_ssh_avg",
        "barotropic_seed_evaluation": "nemo_literal",
        "barotropic_pgf_evaluation": "nemo_literal",
        # dynspg_ts.F90:484-500 reads the CARRIED uu_b/vv_b at the window
        # seed; this card must select that identity by config, not inherit it
        # from whether the state happens to hold the pair.
        "nemo_prognostic_barotropic_state": True,
    }
    for field, value in required.items():
        got = getattr(cfg.barotropic, field)
        if got != value:
            raise ValueError(
                f"{card.case} requires {field}={value!r}, got {got!r}")
    if cfg.barotropic.barotropic_diffusion_alpha != 0.0:
        raise ValueError(
            f"{card.case} forbids unmatched live eta diffusion")
    # All three testcase cards run NEMO's hpg_sco (dynhpg.F90:305-393) with its
    # e3w(Kmm) trapezoid.  The MODEL-level guard can no longer carry this: the
    # trapezoid allow-list was widened to {"nemo_sco", "adcroft"} because
    # hpg_zco (dynhpg.F90:270-296) accumulates the same recurrence, so a card
    # silently swapped to "adcroft" now builds.  Pin it here, on the card,
    # which is what owns the certified identity.
    if cfg.pgf_scheme != "nemo_sco":
        raise ValueError(
            f"{card.case} requires NEMO's hpg_sco pressure gradient "
            f"(pgf_scheme='nemo_sco'), got {cfg.pgf_scheme!r}")
    if cfg.zdf_implicit_solver_evaluation != "nemo_literal":
        raise ValueError(
            f"{card.case} requires the NEMO literal implicit-ZDF program "
            "(which carries NEMO's e3w(Kmm) gradient divisor)")
    if not cfg.tracer_wall_neumann_fill:
        raise ValueError(
            f"{card.case} requires NEMO's closed-wall tracer halo fill")
    if cfg.barotropic.barotropic_reconcile_target != "velocity_avg":
        raise ValueError(
            f"{card.case} requires NEMO's prognostic uu_b(Kaa) velocity frame")
    wet = np.asarray(card.recipe.land_mask) > 0.5
    if card.case in ("GYRE-zco", "ORCA2-zps"):
        if (cfg.momentum_advection != "vector_invariant"
                or cfg.ke_gradient_scheme != "c2"):
            raise ValueError(
                f"{card.case} requires ln_dynadv_vec=.true. with nn_dynkeg=0 "
                "(momentum_advection='vector_invariant', "
                f"ke_gradient_scheme='c2'); got "
                f"{cfg.momentum_advection!r}, {cfg.ke_gradient_scheme!r}")
        tke = cfg.physics.vertical_mixing.tke
        if tke.tke_langmuir_evaluation != "nemo_literal":
            raise ValueError(
                f"{card.case} requires tke_langmuir_evaluation="
                f"'nemo_literal', got {tke.tke_langmuir_evaluation!r}")
        expected_baro_coriolis = (
            "ene_metric" if card.case == "GYRE-zco" else "een_metric"
        )
        if (cfg.barotropic_coriolis_split != "live"
                or cfg.barotropic.barotropic_coriolis != expected_baro_coriolis
                or cfg.barotropic.barotropic_een_coefficient_evaluation
                != "nemo_literal"):
            raise ValueError(
                f"{card.case} requires its live literal E[N]E barotropic "
                "composition")
        if card.case == "GYRE-zco":
            nml = card.resolved_namelist
            assert isinstance(nml, GyreResolvedNamelist)
            resolved = (
                card.dt_s,
                card.n_steps,
                cfg.lateral_viscosity.A_h,
                cfg.gm_redi.kappa_Redi,
                cfg.physics.shortwave_penetration.nemo_time_step_s,
            )
            expected_resolved = (
                nml.rn_Dt_s,
                nml.nn_itend,
                (0.5 * nml.rn_Uv_m_s * nml.rn_Lv_m
                 if nml.ln_dynldf_lap else 0.0),
                0.5 * nml.rn_Ud_m_s * nml.rn_Ld_m,
                nml.rn_Dt_s,
            )
            if resolved != expected_resolved:
                raise ValueError(
                    "GYRE-zco card fields do not resolve from its namelist: "
                    f"got {resolved!r}, expected {expected_resolved!r}"
                )
            if nml.ln_dynldf_blp:
                lv = cfg.lateral_viscosity
                smag = (
                    cfg.lateral_viscosity_operator,
                    cfg.lateral_viscosity_e3_weighting,
                    cfg.lateral_viscosity_coefficient_source,
                    lv.A_h, lv.B_h, lv.C_smag, lv.C_smag_lap, lv.C_leith,
                )
                expected_smag = (
                    "nemo_div_curl", "nemo_e3", "nemo_smag_blp",
                    0.0, 0.0, nml.rn_csmc, 0.0, 0.0,
                )
                if smag != expected_smag:
                    raise ValueError(
                        "GYRE-zco Smagorinsky bilaplacian does not resolve "
                        f"from its namelist: got {smag!r}, expected "
                        f"{expected_smag!r}")
            expected_shape = (
                20 * nml.nn_GYRE + 2, 30 * nml.nn_GYRE + 2)
            if wet.shape != expected_shape:
                raise ValueError(
                    f"GYRE-zco grid {wet.shape!r} disagrees with "
                    f"nn_GYRE={nml.nn_GYRE} ({expected_shape!r})"
                )
            require_rotation = (
                np.any(np.asarray(card.recipe.grid.f_T) != 0.0)
                and np.count_nonzero(np.any(wet, axis=1))
                == expected_shape[0] - 2
                and np.all(np.asarray(card.recipe.grid.sin_alpha_u) != 0.0)
            )
            if not require_rotation:
                raise ValueError("GYRE-zco requires a live rotated beta-plane")
            if card.surface_boundary_condition != "gyre_usrdef_sbc":
                raise ValueError("GYRE-zco requires the analytic usrdef_sbc card")
        else:
            if cfg.eos != "nemo_eos80" or cfg.vorticity_scheme != "een_total":
                raise ValueError("ORCA2-zps requires EOS-80 and EEN vorticity")
            sh2_tuple = (
                tke.tke_shear_production,
                tke.tke_shear_avm_weighting,
                tke.tke_shear_evaluation_stage,
                tke.tke_shear_metric_source,
            )
            expected_sh2 = (
                "nemo_face_native_nbb2", "nemo_face", "step_entry",
                "nemo_qco_live_face",
            )
            if sh2_tuple != expected_sh2:
                raise ValueError(
                    "ORCA2-zps requires the RK3 zdf_sh2 Nbb*Nbb face-native "
                    f"selector tuple {expected_sh2!r}, got {sh2_tuple!r}")
            if not tke.bottom_tke_bc:
                raise ValueError(
                    "ORCA2-zps requires the executed zdftke bottom-friction "
                    "Dirichlet boundary (ln_drg_OFF=.false.)")
            if int(tke.eice) != 1:
                raise ValueError(
                    "ORCA2-zps requires NEMO nn_eice=1 ice attenuation "
                    "(zdftke.F90:255 tanh(10*fr_i))")
            if card.surface_boundary_condition != "ncar_core_sbcblk":
                raise ValueError("ORCA2-zps requires the NCAR/CORE sbcblk card")
            if card.surface_input_operator != "nemo_fld_read":
                raise ValueError("ORCA2-zps requires the shared NEMO fld_read map")
            if card.icebergs_enabled is not False or card.iceberg_inputs != ():
                raise ValueError(
                    "ORCA2-zps comparison card requires ln_icebergs=F and no "
                    "iceberg inputs"
                )
            if not card.unmeasured_features:
                raise ValueError(
                    "ORCA2-zps must fail-closed while selected mechanisms "
                    "remain unmeasured"
                )
        return
    if card.case.startswith(
            ("VORTEX-", "VORTEX_VEC-", "VORTEX_SMT-", "VORTEX_SMT_VEC-",
             "VORTEX_SMT1_VEC-", "VORTEX_SMT2_VEC-", "VORTEX_SMT3_VEC-",
             "VORTEX_SMT4_VEC-")):
        # Decision 88's seamount cards run the SAME two momentum decks; every
        # switch this branch checks is the same switch, so they are checked
        # by it rather than by a second copy of it.
        vector = card.case.startswith(
            ("VORTEX_VEC-", "VORTEX_SMT_VEC-", "VORTEX_SMT1_VEC-",
             "VORTEX_SMT2_VEC-", "VORTEX_SMT3_VEC-", "VORTEX_SMT4_VEC-"))
        # VORTEX is the first card on this identity with a LIVE rotation
        # operator, so the structural-elimination escape below must not be
        # reachable for it.  Round 1 declared the operator as a gap; round 2
        # transcribed it, so what is checked here is that the card selects
        # NEMO's energy-and-enstrophy triad rather than legoESM's 4-point
        # C-grid average, on both the baroclinic and the barotropic arm.
        if card.unmeasured_features != VORTEX_UNMEASURED:
            raise ValueError(
                "VORTEX-zco's declared gaps must match VORTEX_UNMEASURED "
                "exactly; a card that declares a different set has not been "
                "checked against what this validator proves")
        # The two decks differ in exactly what the vorticity routine is
        # handed, which is decided by the momentum advection form, not by the
        # vorticity namelist: both select ln_dynvor_een (namelist_cfg:193).
        # dynvor.f90:855-868 reads the resolved advection form and sets the
        # total vorticity to Coriolis plus the metric term under flux form and
        # to Coriolis plus the RELATIVE vorticity under vector form.
        if vector:
            if cfg.vorticity_scheme != "een_total":
                raise ValueError(
                    "VORTEX_VEC-zco requires vorticity_scheme='een_total': "
                    "namelist_cfg:182 selects vector form, so dynvor.f90:"
                    "861-864 sets ntot = np_CRV and the triad runs on the "
                    "relative vorticity as well as the planetary one")
            if cfg.momentum_advection != "vector_invariant":
                raise ValueError(
                    "VORTEX_VEC-zco requires vector-invariant momentum "
                    "(namelist_cfg:182 ln_dynadv_vec)")
            if cfg.ke_gradient_scheme != "c2":
                raise ValueError(
                    "VORTEX_VEC-zco requires the mean-of-squares kinetic "
                    "energy gradient (namelist_cfg:183 nn_dynkeg = 0), not "
                    "the Hollingsworth correction")
            if cfg.vertical_momentum_scheme != "nemo_advective":
                raise ValueError(
                    "VORTEX_VEC-zco runs dyn_zad for the vertical advection "
                    "of momentum (dynadv.f90:138); the flux-form vertical UP3 "
                    "flux is not called on this deck")
            if cfg.momentum_flux_scheme != "upwind":
                raise ValueError(
                    "VORTEX_VEC-zco must not leave the OTHER card's flux-form "
                    "momentum scheme selected; dyn_adv never calls one on a "
                    "vector-form deck, so this carries the same inert value "
                    "the GYRE and ORCA2 vector cards carry")
        elif cfg.vorticity_scheme != "een_planetary":
            raise ValueError(
                "VORTEX-zco requires vorticity_scheme='een_planetary': "
                "namelist_cfg:193 selects ln_dynvor_een and :182 selects "
                "flux form, so dynvor.F90:874 plus dyn_vor_init:891-893 run "
                "vor_een on np_CME, whose metric term vanishes on this "
                "Cartesian mesh. Any other scheme substitutes a different "
                "Coriolis operator for NEMO's")
        if not vector and cfg.momentum_advection != "flux_form":
            raise ValueError(
                "VORTEX-zco requires flux-form momentum "
                "(namelist_cfg:185 ln_dynadv_up3)")
        if cfg.coriolis_scheme != "explicit_ab2":
            raise ValueError(
                "VORTEX-zco carries f inside the triad, so the Matsuno "
                "rotation must be off (coriolis_scheme='explicit_ab2')")
        if (cfg.barotropic.barotropic_coriolis != "een_metric"
                or cfg.barotropic_coriolis_split != "live"):
            raise ValueError(
                "VORTEX-zco requires the matching barotropic EEN Coriolis "
                "(dynspg_ts.F90:1326-1345) and the live depth-mean split")
        # The np_CME metric term is dropped only because it is bitwise zero
        # here; prove that against the card's OWN mesh, not against the
        # namelist's promise (usrdef_hgr.F90:160-163).
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            assert_een_planetary_metric_term_vanishes,
        )
        if not vector:
            # The np_CME metric term is DROPPED on the flux card only because
            # this mesh makes it bitwise zero.  Under vector form NEMO never
            # forms it at all (dynvor.f90:861-864), so the proof belongs to
            # the flux card; running it here would assert something the
            # vector card does not rely on.
            assert_een_planetary_metric_term_vanishes(card.recipe.grid)
        if not np.any(np.asarray(card.recipe.grid.ff_f) != 0.0):
            raise ValueError(
                f"{card.case} requires a live beta-plane Coriolis at F "
                "points")
        # usrdef_zgr.F90 closes the box, so exactly the two outermost rows
        # and columns are land at EVERY rung of the resolution ladder.  The
        # expected count is taken from the card's own mask shape rather than
        # hard-coded at 61, which would silently exempt the refined rungs.
        wet_rows = np.count_nonzero(np.any(wet, axis=1))
        if wet_rows != np.shape(wet)[0] - 2:
            raise ValueError(
                f"{card.case} requires the {np.shape(wet)[0] - 2} wet rows of "
                f"its closed {np.shape(wet)[0]}x{np.shape(wet)[1]} box, "
                f"got {wet_rows}")
        if card.recipe.z_coord.nemo_een_barotropic is None:
            raise ValueError(
                "VORTEX-zco requires NEMO's frozen barotropic EEN operands")
        # namelist_cfg:77 ln_usr=.true. with usrdef_sbc.F90:60-68 writing
        # zeros; namelist_cfg:114 ln_drg_OFF; :158 ln_traldf_OFF;
        # :222 ln_dynldf_OFF.
        if card.surface_boundary_condition != "none":
            raise ValueError(
                "VORTEX-zco has no surface forcing (usrdef_sbc writes zeros)")
        if card.case == "VORTEX_SMT4_VEC-zps":
            lv = cfg.lateral_viscosity
            resolved_dynldf = (
                lv.A_h, lv.A_h_lat_scaling, lv.A_h_floor, lv.B_h,
                lv.C_smag, lv.C_smag_lap, lv.C_leith,
                cfg.lateral_viscosity_operator,
                cfg.lateral_viscosity_e3_weighting,
                cfg.lateral_viscosity_coefficient_source,
                cfg.lateral_side_bc,
            )
            expected_dynldf = (
                0.5 * _SMT4_RN_UV * 30.0e3, False, 0.0, 0.0,
                0.0, 0.0, 0.0, "nemo_div_curl", "nemo_e3",
                "nemo_ldf_c2d", "free_slip",
            )
            if resolved_dynldf != expected_dynldf:
                raise ValueError(
                    "VORTEX_SMT4_VEC-zps requires ORCA2 rung 0's level "
                    "Laplacian div-curl momentum diffusion and Decision 93's "
                    "mode-20 rn_Uv=0.1 m/s stand-in")
        elif (cfg.lateral_viscosity.A_h, cfg.lateral_viscosity.B_h, cfg.K_h,
                cfg.bottom_drag.bottom_drag_r) != (0.0, 0.0, 0.0, 0.0):
            raise ValueError(
                "VORTEX-zco requires ln_traldf_OFF, ln_dynldf_OFF and "
                "ln_drg_OFF (no lateral diffusion, no bottom drag)")
        # EVERY VORTEX card but rung SMT-2 resolves ln_drg_OFF
        # (namelist_cfg:114), so none of them may carry a drag law -- checked
        # here, outside the rung block, because the older bottom_drag_r test
        # above passes any NEMO scheme whose legacy rate happens to be zero.
        if card.case not in ("VORTEX_SMT2_VEC-zps", "VORTEX_SMT3_VEC-zps",
                             "VORTEX_SMT4_VEC-zps") and (
                cfg.bottom_drag.bottom_drag_scheme != "legacy"
                or cfg.zdf_drag_in_matrix
                or cfg.barotropic_drag_substep):
            raise ValueError(
                f"{card.case} resolves ln_drg_OFF (namelist_cfg:114); "
                "only rung SMT-2 carries a drag law")
        # Decision 93 rung SMT-1 moves exactly this pair, and the enhanced
        # vertical diffusion that rung 0 runs beside it; every other card on
        # this identity keeps the shipped VORTEX namzdf block.
        if card.case in ("VORTEX_SMT1_VEC-zps", "VORTEX_SMT2_VEC-zps",
                          "VORTEX_SMT3_VEC-zps", "VORTEX_SMT4_VEC-zps"):
            if (cfg.A_v, cfg.K_v) != (_SMT1_RN_AVM0, _SMT1_RN_AVT0):
                raise ValueError(
                    f"{card.case} requires ORCA2 rung 0's rn_avm0="
                    f"{_SMT1_RN_AVM0} and rn_avt0={_SMT1_RN_AVT0}")
            _ph = cfg.physics
            if _ph is None or _ph.convection.scheme != "enhanced_diffusion":
                raise ValueError(
                    f"{card.case} requires ln_zdfevd=.true. as an "
                    "explicit enhanced-vertical-diffusion selection")
            _ed = _ph.convection.enhanced_diffusion
            if (_ed.K_conv, _ed.nu_conv, _ed.K_bg, _ed.nu_bg) != (
                    _SMT1_RN_EVD, 0.0, 0.0, 0.0):
                raise ValueError(
                    f"{card.case} requires rn_evd=100 on the tracer "
                    "arm and nn_evdm=0 (no convective viscosity)")
            if (_ed.n2_threshold, _ed.two_level_trigger) != (-1.0e-12, True):
                raise ValueError(
                    f"{card.case} requires zdfevd's own trigger, "
                    "MIN(rn2, rn2b) <= -1.e-12 (zdfevd.F90:93)")
            if _ph.vertical_mixing.scheme != "none":
                raise ValueError(
                    f"{card.case} resolves ln_zdfcst with a uniform "
                    "background; a closure here would be a second one")
            # Rung SMT-2 and ONLY rung SMT-2 carries namdrg's linear drag.
            _bd = cfg.bottom_drag
            _want_lin = card.case in ("VORTEX_SMT2_VEC-zps",
                                      "VORTEX_SMT3_VEC-zps",
                                      "VORTEX_SMT4_VEC-zps")
            if _want_lin:
                if _bd.bottom_drag_scheme != "nemo_linear":
                    raise ValueError(
                        f"{card.case} requires ORCA2 rung 0's linear "
                        "bottom drag (ln_lin, rung-0 namelist_cfg:270), got "
                        f"bottom_drag_scheme={_bd.bottom_drag_scheme!r}")
                if (_bd.bottom_drag_cd0, _bd.bottom_drag_uc0) != (
                        _SMT2_RN_CD0, _SMT2_RN_UC0):
                    raise ValueError(
                        f"{card.case} requires rn_Cd0="
                        f"{_SMT2_RN_CD0} (namelist_ref:834) and rn_Uc0="
                        f"{_SMT2_RN_UC0} (namelist_ref:835)")
                if (_bd.bottom_drag_bbl_thickness,
                        _bd.bottom_drag_bg_velocity,
                        _bd.bottom_drag_r) != (0.0, 0.0, 0.0):
                    raise ValueError(
                        f"{card.case} applies the drag to the bottom "
                        "cell alone, with no boost and no legacy rate "
                        "(ln_boost=.false., namelist_ref:839)")
                if not (cfg.zdf_drag_in_matrix and cfg.zdf_baroclinic_only
                        and cfg.barotropic_drag_substep):
                    raise ValueError(
                        f"{card.case} resolves ln_drgimp=.true. "
                        "(namelist_ref:817) with ln_dynspg_ts=.true., which "
                        "is one composition: the implicit bottom-cell "
                        "diagonal, the baroclinic-only solve and the frozen "
                        "rCdU_bot in the external-mode substeps")
            if card.case in ("VORTEX_SMT3_VEC-zps",
                             "VORTEX_SMT4_VEC-zps"):
                gm = cfg.gm_redi
                if gm is None:
                    raise ValueError(
                        "VORTEX_SMT3_VEC-zps requires ORCA2 rung 0's "
                        "laplacian isoneutral tracer diffusion")
                expected_gm = {
                    "kappa_GM": 0.0,
                    "kappa_Redi": 270.0,
                    "S_max": 0.01,
                    "slope_scheme": "nemo_iso_lap",
                    "slope_density": "neutral",
                    "slope_limit": "nemo_cap",
                    "slope_positions": "nemo_native",
                    "msc_stabilize": True,
                    "implicit_K33": True,
                    "kappa_redi_horizontal_evaluation":
                        "nemo_metric_literal",
                    "kappa_redi_diffusive_velocity": _SMT3_RN_UD,
                }
                for name, expected_value in expected_gm.items():
                    if getattr(gm, name) != expected_value:
                        raise ValueError(
                            "VORTEX_SMT3_VEC-zps requires the resolved "
                            f"namtra_ldf value {name}={expected_value!r}, got "
                            f"{getattr(gm, name)!r}")
                if cfg.K_h != 0.0:
                    raise ValueError(
                        "VORTEX_SMT3_VEC-zps runs isoneutral diffusion, not "
                        "a second geopotential K_h operator")
            elif cfg.gm_redi is not None:
                raise ValueError(
                    f"{card.case} resolves ln_traldf_OFF before SMT-3")
        elif (cfg.A_v, cfg.K_v) != (1.0e-4, 0.0):
            raise ValueError(
                "VORTEX-zco requires rn_avm0=1.0e-4 and rn_avt0=0.0")
        if cfg.adaptive_implicit_vertadv:
            raise ValueError(
                "VORTEX-zco leaves ln_zad_Aimp at its .false. default; the "
                "Courant-dependent implicit vertical advection must be OFF")
        # namelist_cfg:130-138 (&nameos), decision 69.  The eddy's temperature
        # is DEFINED by inverting this law (usrdef_istate.F90:83-88), so a card
        # on any other equation of state is not this experiment.  The
        # coefficients are checked field by field because the shared defaults
        # are DINO's and every one of them differs.
        if cfg.eos != "nemo_seos" or cfg.eos_nemo_seos != _VORTEX_SEOS:
            raise ValueError(
                "VORTEX-zco requires NEMO's simplified equation of state with "
                "its own &nameos coefficients (ln_seos, rn_a0=0.28 and every "
                "other coefficient zero); the shared NemoSEOSConfig defaults "
                "are DINO's and would silently run a different fluid")
        return

    # The namelists select ENS, while these Cartesian cases have f=0 and only
    # one wet y row.  Prove the inherited rotation operator is structurally
    # eliminated; otherwise reject rather than silently run an AL81/Matsuno
    # third model.
    f_t = np.asarray(card.recipe.grid.f_T)
    if np.any(f_t != 0.0) or np.count_nonzero(np.any(wet, axis=1)) != 1:
        raise ValueError(
            f"{card.case} legacy rotation is permitted only when f=0 and "
            "the meridional operator is structurally absent")


def validate_nemo_testcase_card_for_execution(card: NEMOTestcaseCard) -> None:
    """Reject a structurally valid card until every selected arm is measured."""
    validate_nemo_testcase_card(card)
    if card.unmeasured_features:
        unresolved = ", ".join(card.unmeasured_features)
        raise ValueError(
            f"{card.case} is not execution-ready; unresolved selected arms: "
            f"{unresolved}"
        )


def build_nemo_testcase_card(
    case: str, *, deck_root: str | Path | None = None,
    namelist: GyreResolvedNamelist | None = None,
) -> NEMOTestcaseCard:
    """Fail-closed dispatch for the certified phase-2 cards."""

    builders = {
        "LOCK_EXCHANGE-zco": build_lock_exchange_zco_card,
        "OVERFLOW-zps": build_overflow_zps_card,
        "VORTEX-zco": build_vortex_zco_card,
        "VORTEX_VEC-zco": lambda: build_vortex_zco_card("vector"),
        # Decision 74's resolution ladder (operator note BZ).
        "VORTEX-15km-zco": lambda: build_vortex_zco_card("flux", "15km"),
        "VORTEX_VEC-15km-zco": lambda: build_vortex_zco_card("vector", "15km"),
        "VORTEX-10km-zco": lambda: build_vortex_zco_card("flux", "10km"),
        "VORTEX_VEC-10km-zco": lambda: build_vortex_zco_card("vector", "10km"),
        # Decision 88: the same two momentum decks over a Gaussian seamount
        # with z partial bottom cells.
        "VORTEX_SMT-zps": build_vortex_smt_zps_card,
        "VORTEX_SMT_VEC-zps": lambda: build_vortex_smt_zps_card("vector"),
        # Decision 93's seamount mini-ladder, rung 1 (vector deck only).
        "VORTEX_SMT1_VEC-zps": lambda: build_vortex_smt_zps_card(
            "vector", "smt1"),
        # Rung 2: the same deck with namdrg's linear bottom drag.
        "VORTEX_SMT2_VEC-zps": lambda: build_vortex_smt_zps_card(
            "vector", "smt2"),
        "VORTEX_SMT3_VEC-zps": lambda: build_vortex_smt_zps_card(
            "vector", "smt3"),
        "VORTEX_SMT4_VEC-zps": lambda: build_vortex_smt_zps_card(
            "vector", "smt4"),
    }
    if case == "ORCA2-zps":
        if namelist is not None:
            raise ValueError("ORCA2-zps does not accept a GYRE namelist")
        if deck_root is None:
            raise ValueError("ORCA2-zps requires an explicit deck_root")
        return build_orca2_zps_card(deck_root)
    if case == "ORCA2G1-flat":
        if deck_root is None:
            raise ValueError("ORCA2G1-flat requires an explicit deck_root")
        return build_orca2g1_flat_card(deck_root)
    if case == "GYRE-zco":
        if deck_root is not None:
            raise ValueError("GYRE-zco does not accept deck_root")
        return build_gyre_zco_card(
            GYRE_SHIPPED_NAMELIST if namelist is None else namelist)
    if namelist is not None:
        raise ValueError(f"{case} does not accept a GYRE namelist")
    if case not in builders:
        raise ValueError(
            f"unknown NEMO testcase {case!r}; expected one of "
            f"{sorted({*builders, 'GYRE-zco', 'ORCA2-zps'})}"
        )
    return builders[case]()


def with_first_wzv_after_ssh(model_config, form):
    """MEASUREMENT ARM: run a card with a different after-SSH form stated.

    The cards state their own form and this never changes one of them; it
    exists so a gate can score the SAME card under both forms in one run and
    report a before/after pair, which is what an operator decision about
    switching a card needs.  ``None`` returns the configuration unchanged, so
    the default arm is byte-identical to no flag at all.

    Refuses a card that never reaches NEMO's own first ``wzv`` call: an arm
    that silently does nothing would report "no change" as if it were a
    measurement.
    """
    if form is None:
        return model_config
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
        NEMO_FIRST_WZV_AFTER_SSH_FORMS,
    )
    if form not in NEMO_FIRST_WZV_AFTER_SSH_FORMS:
        raise ValueError(
            f"after-SSH arm {form!r} is not one of "
            f"{list(NEMO_FIRST_WZV_AFTER_SSH_FORMS)}")
    if getattr(model_config, "zad_qco_evaluation", "generic") != "nemo_literal":
        raise ValueError(
            "this card does not resolve NEMO's own first wzv call "
            "(zad_qco_evaluation is not 'nemo_literal'), so an after-SSH arm "
            "on it would measure nothing")
    return model_config._replace(nemo_first_wzv_after_ssh=form)


# --- SWG (NEMO 5.0.2 tests/SWG): shallow-water engine, round-1 skeleton ---
# This is a pure configuration of the shared lat-lon C-grid lane.  The card is
# deliberately not executable until the three source-selected arms in
# SWG_UNMEASURED exist in that lane; validate_nemo_testcase_card_for_execution
# therefore refuses it instead of silently substituting the GYRE RK3 program.


class SwgResolvedNamelist(NamedTuple):
    """Resolved shipped SWG choices, including inert SWE-deck selections."""

    # namctl: every compiled nemogcm.f90:199 read.  output.namelist.dyn:1-23
    # is the probe's resolved echo; all controls retain namelist_ref values.
    sn_cfctl: tuple[tuple[str, bool | int], ...] = (
        ("l_runstat", False), ("l_trcstat", False), ("l_obsstat", False),
        ("l_oceout", False), ("l_layout", False), ("l_prtctl", False),
        ("l_prttrc", False), ("l_oasout", False), ("procmin", 0),
        ("procmax", 1_000_000), ("procincr", 1), ("ptimincr", 1),
    )
    ln_timing: bool = False
    ln_diacfl: bool = False
    nn_isplt: int = 1
    nn_jsplt: int = 1
    nn_ictls: int = 0
    nn_npfchk: int = 0
    nn_ictle: int = 0
    nn_jctls: int = 0
    nn_jctle: int = 0
    # namcfg: every compiled nemogcm.f90:201 read.  With ln_read_cfg=False,
    # cn_domcfg is inert: usr_def_nam is selected (nemogcm.f90:292-296),
    # ln_closea is forced false (:402), and the remaining file consumers are
    # guarded in mppini.f90:204-205, domhgr.f90:101-117,
    # domzgr.f90:111-117, and dommsk.f90:286-303.  ln_write_cfg=False makes
    # cn_domcfg_out inert at its functional consumer (domain.f90:253).
    ln_read_cfg: bool = False
    cn_domcfg: str = "domain_cfg"
    ln_closea: bool = False
    ln_write_cfg: bool = False
    cn_domcfg_out: str = "domain_cfg_out"
    # namrun: every compiled domain.f90:282-286 read.  Values are the shipped
    # EXPREF deck over namelist_ref; acquisition-only 10-step overrides are not
    # card values.  nn_stocklist is inert because both functional consumers
    # are guarded by ln_rst_list=False (restart.f90:103-110,197-211).
    cn_ocerst_indir: str = "."
    cn_ocerst_outdir: str = "."
    nn_stocklist: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    ln_rst_list: bool = False
    nn_no: int = 0
    cn_exp: str = "SWG"
    cn_ocerst_in: str = "restart"
    cn_ocerst_out: str = "restart"
    nn_it000: int = 1
    nn_itend: int = 172800
    nn_date0: int = 10101
    nn_time0: int = 0
    nn_leapy: int = 30
    nn_write: int = 480
    nn_istate: int = 1
    ln_rstart: bool = False
    # Compiled domain.f90:282-286 reads these namrun defaults even though the
    # shipped cfg does not override them.
    ln_1st_euler: bool = False
    nn_rstctl: int = 0
    nn_stock: int = 0
    ln_mskland: bool = False
    ln_clobber: bool = True
    nn_chunksz: int = 0
    ln_cfmeta: bool = False
    ln_xios_read: bool = False
    nn_wxios: int = 0
    # key_top is absent, so this read is inert: the compiled init/step call
    # lists contain no TOP caller, and the only remaining executable occurrence
    # merely resets it false in root control output (domain.f90:371).
    ln_top: bool = True
    # namdom: every compiled domain.f90:287 read.
    rn_Dt_s: float = 3600.0
    rn_atfp: float = 0.1
    ln_c1d: bool = False
    ln_meshmask: bool = False
    ln_shuman: bool = False
    # namtile: every compiled domain.f90:288 read.  The lengths are inert
    # because ln_tile=False skips their functional uses in
    # domtile.f90:101-119 as well as domain.f90:446-472.
    ln_tile: bool = False
    nn_ltile_i: int = 99999
    nn_ltile_j: int = 10
    # namnc4: every compiled domain.f90:289 read; the chunk counts are carried
    # into snc4set but their only functional consumer is guarded by
    # snc4set%luse=False (iom_nf90.f90:684-705).
    nn_nchunks_i: int = 4
    nn_nchunks_j: int = 4
    nn_nchunks_k: int = 31
    ln_nc4zip: bool = False
    # namusr_def; compiled usrdef_nam.f90:138-167
    nn_SWG: int = 4
    jpkglo: int = 2
    rn_theta_deg: float = 0.0
    nn_gc: int = 2
    rn_domsiz_m: float = 2_000_000.0
    rn_dx_m: float = 100_000.0
    rn_tau_pa: float = 0.20
    rn_modified_grav_m_s2: float = 0.02
    rn_rfr_s: float = 1.0e-7
    rn_beta_m_s: float = 2.0e-11
    rn_f0_s: float = 0.7e-4
    nn_dynldf_lap_typ: int = 1
    ln_dynldf_lap_PM: bool = False
    # These three values are inert: the compiled-tree census finds no consumers,
    # only their declarations and namelist read remain
    # (usrdef_nam.f90:56-58,143).
    rn_abp: float = 1.0e-2
    nn_cnp: int = 1
    rn_fsp_s: float = 0.0
    ln_Iperio: bool = False
    ln_Jperio: bool = False
    # built keys, tests/SWG_OMIP_L1/cpp_SWG_OMIP_L1.fcm
    key_xios: bool = False
    key_qco: bool = True
    key_vco_3d: bool = True
    key_RK3: bool = True
    # namsbc: every variable read by compiled sbcmod.f90:157-163.  Values not
    # overridden by the shipped deck are resolved from namelist_ref and the
    # operator probe's ocean.output:472-494.
    nn_fsbc: int = 1
    ln_usr_sbc: bool = True
    ln_flx: bool = False
    ln_blk: bool = False
    ln_abl: bool = False
    ln_cpl: bool = False
    ln_mixcpl: bool = False
    nn_components: int = 0
    nn_ice: int = 0
    ln_ice_embd: bool = False
    ln_traqsr: bool = False
    ln_dm2dc: bool = False
    ln_rnf: bool = False
    nn_fwb: int = 0
    ln_ssr: bool = False
    ln_apr_dyn: bool = False
    ln_wave: bool = False
    nn_lsm: int = 0
    # namlbc: compiled dommsk.f90:149.
    rn_shlat: float = 0.0
    ln_vorlat: bool = False
    # nambdy: every compiled dommsk.f90:150-155 read.  ln_bdy=False makes the
    # remaining controls inert: nb_bdy can only force an already-false ln_bdy
    # false (bdyini.f90:164), while the reread/open in mppini.f90:200-205 and the
    # mask consumer in dommsk.f90:192-203 both require ln_bdy, bdy_init's
    # functional branch requires it (bdyini.f90:164-189), and the compiled SWE
    # free-surface boundary consumers require it (sshwzv.f90:152-156,221-225,
    # 311-315).
    ln_bdy: bool = False
    nb_bdy: int = 0
    ln_coords_file: bool = True
    cn_coords_file: str = "coordinates.bdy.nc"
    ln_mask_file: bool = False
    cn_mask_file: str = ""
    cn_dyn2d: str = "none"
    nn_dyn2d_dta: int = 0
    cn_dyn3d: str = "none"
    nn_dyn3d_dta: int = 0
    cn_tra: str = "none"
    nn_tra_dta: int = 0
    ln_tra_dmp: bool = False
    ln_dyn3d_dmp: bool = False
    rn_time_dmp_days: float = 1.0
    rn_time_dmp_out_days: float = 1.0
    cn_ice: str = "none"
    nn_ice_dta: int = 0
    ln_vol: bool = False
    nn_volctl: int = 1
    nn_rimwidth: int = 10
    # namdrg is inert in SWE, but its shipped selection remains stated.  The
    # complete compiled initialization and step call lists contain neither
    # zdf_phy_init nor zdf_phy (nemogcm.f90:332-352; stprk3.f90:122-321).
    ln_drg_OFF: bool = True
    # namdyn_adv / namdyn_vor
    ln_dynadv_OFF: bool = False
    ln_dynadv_vec: bool = True
    nn_dynkeg: int = 0
    ln_dynadv_cen2: bool = False
    ln_dynadv_up3: bool = False
    ln_dynvor_ene: bool = False
    ln_dynvor_ens: bool = True
    ln_dynvor_enT: bool = False
    ln_dynvor_een: bool = False
    ln_dynvor_mix: bool = False
    nn_e3f_typ: int = 1
    ln_dynvor_msk: bool = True
    # nam_vvl: every variable read by compiled domqco.f90:303-306.
    ln_vvl_zstar: bool = True
    ln_vvl_ztilde: bool = False
    ln_vvl_layer: bool = False
    ln_vvl_ztilde_as_zstar: bool = False
    ln_vvl_zstar_at_eqtor: bool = False
    rn_ahe3: float = 0.0
    rn_rst_e3t_days: float = 30.0
    rn_lf_cutoff_days: float = 5.0
    rn_zdef_max: float = 0.9
    ln_vvl_dbg: bool = False
    nn_vvl_interp: int = 2
    # These three namdyn_spg deck values are inert: the SWE engine never calls
    # dyn_spg_init and its stepper never calls dyn_spg.  They remain stated so
    # a call-graph change cannot become a hidden choice; the complete compiled
    # call lists are nemogcm.f90:332-352 and stprk3.f90:122-321.
    ln_dynspg_exp: bool = True
    nn_bt_flt: int = 3
    rn_bt_alpha: float = 0.07
    # namdyn_ldf: every variable read by compiled ldfdyn.f90:177-180.
    ln_dynldf_OFF: bool = False
    nn_dynldf_typ: int = 0
    ln_dynldf_lap: bool = True
    ln_dynldf_blp: bool = False
    ln_dynldf_lev: bool = True
    ln_dynldf_hor: bool = False
    ln_dynldf_iso: bool = False
    nn_ahm_ijk_t: int = 0
    rn_Uv_m_s: float = 2.0
    rn_Lv_m: float = 500.0
    rn_ahm_b_m2_s: float = 0.0
    rn_csmc: float = 3.5
    rn_minfac: float = 1.0
    rn_maxfac: float = 1.0
    # These nine namzdf/namzdf_tke deck values are inert: the SWE engine never
    # calls zdf_phy_init and its stepper never calls zdf_phy (same call lists).
    ln_zdftke: bool = True
    ln_zdfevd: bool = True
    nn_evdm: int = 1
    rn_evd_m2_s: float = 100.0
    rn_avm0_m2_s: float = 1.2e-4
    rn_avt0_m2_s: float = 1.2e-5
    nn_avb: int = 0
    nn_havtb: int = 0
    nn_etau: int = 0


SWG_NAMELIST = SwgResolvedNamelist()
# Maddison et al. double-gyre protocol selected by the user on 2026-10-12.
# It is a second resolved namelist for the same card, not a second card.
SWG_MADDISON_NAMELIST = SWG_NAMELIST._replace(
    nn_SWG=16,
    nn_itend=1_866_240,
    nn_write=1_728,
    nn_stock=1_866_240,
    rn_Dt_s=50.0,
    ln_meshmask=True,
    rn_domsiz_m=4_000_000.0,
    rn_tau_pa=0.10,
    rn_modified_grav_m_s2=9.80665,
    rn_Lv_m=10.0,
)
# Frozen transcription of the compiled SWE readers, expressed in card field
# names.  This is intentionally independent of ``SwgResolvedNamelist._fields``
# so the inventory test detects a removed field instead of deriving its own
# expectation from the object under test.
SWG_COMPILED_NAMELIST_READS: dict[str, tuple[str, ...]] = {
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/nemogcm.f90:199
    "namctl": (
        "sn_cfctl", "ln_timing", "ln_diacfl", "nn_isplt", "nn_jsplt",
        "nn_ictls", "nn_npfchk", "nn_ictle", "nn_jctls", "nn_jctle",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/nemogcm.f90:201
    "namcfg": (
        "ln_read_cfg", "cn_domcfg", "ln_closea", "ln_write_cfg",
        "cn_domcfg_out",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/domain.f90:282-286
    "namrun": (
        "cn_ocerst_indir", "cn_ocerst_outdir", "nn_stocklist", "ln_rst_list",
        "nn_no", "cn_exp", "cn_ocerst_in", "cn_ocerst_out", "ln_rstart",
        "nn_rstctl", "nn_it000", "nn_itend", "nn_date0", "nn_time0",
        "nn_leapy", "nn_istate", "nn_stock", "nn_write", "ln_mskland",
        "ln_clobber", "nn_chunksz", "ln_1st_euler", "ln_cfmeta",
        "ln_xios_read", "nn_wxios", "ln_top",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/domain.f90:287
    "namdom": ("rn_Dt_s", "rn_atfp", "ln_c1d", "ln_meshmask", "ln_shuman"),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/domain.f90:288
    "namtile": ("ln_tile", "nn_ltile_i", "nn_ltile_j"),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/domain.f90:289
    "namnc4": ("nn_nchunks_i", "nn_nchunks_j", "nn_nchunks_k", "ln_nc4zip"),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/dommsk.f90:149
    "namlbc": ("rn_shlat", "ln_vorlat"),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/dommsk.f90:150-155
    "nambdy": (
        "ln_bdy", "nb_bdy", "ln_coords_file", "cn_coords_file",
        "ln_mask_file", "cn_mask_file", "cn_dyn2d", "nn_dyn2d_dta",
        "cn_dyn3d", "nn_dyn3d_dta", "cn_tra", "nn_tra_dta", "ln_tra_dmp",
        "ln_dyn3d_dmp", "rn_time_dmp_days", "rn_time_dmp_out_days", "cn_ice",
        "nn_ice_dta", "ln_vol", "nn_volctl", "nn_rimwidth",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/domqco.f90:303-306
    "nam_vvl": (
        "ln_vvl_zstar", "ln_vvl_ztilde", "ln_vvl_layer",
        "ln_vvl_ztilde_as_zstar", "ln_vvl_zstar_at_eqtor", "rn_ahe3",
        "rn_rst_e3t_days", "rn_lf_cutoff_days", "rn_zdef_max", "ln_vvl_dbg",
        "nn_vvl_interp",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/sbcmod.f90:157-163
    "namsbc": (
        "nn_fsbc", "ln_usr_sbc", "ln_flx", "ln_blk", "ln_abl", "ln_cpl",
        "ln_mixcpl", "nn_components", "nn_ice", "ln_ice_embd", "ln_traqsr",
        "ln_dm2dc", "ln_rnf", "nn_fwb", "ln_ssr", "ln_apr_dyn", "ln_wave",
        "nn_lsm",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/dynadv.f90:162
    "namdyn_adv": (
        "ln_dynadv_OFF", "ln_dynadv_vec", "nn_dynkeg", "ln_dynadv_cen2",
        "ln_dynadv_up3",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/dynvor.f90:813-814
    "namdyn_vor": (
        "ln_dynvor_ens", "ln_dynvor_ene", "ln_dynvor_enT", "ln_dynvor_een",
        "nn_e3f_typ", "ln_dynvor_mix", "ln_dynvor_msk",
    ),
    # tests/SWG_OMIP_L1/BLD/ppsrc/nemo/ldfdyn.f90:177-180
    "namdyn_ldf": (
        "ln_dynldf_OFF", "nn_dynldf_typ", "ln_dynldf_lap", "ln_dynldf_blp",
        "ln_dynldf_lev", "ln_dynldf_hor", "ln_dynldf_iso", "nn_ahm_ijk_t",
        "rn_Uv_m_s", "rn_Lv_m", "rn_ahm_b_m2_s", "rn_csmc", "rn_minfac",
        "rn_maxfac",
    ),
}
SWG_DEVIATIONS: tuple[tuple[str, bool, bool, str], ...] = (
    ("key_xios", True, False, "conda-scalarmath reference toolchain"),
)
SWG_UNMEASURED: tuple[str, ...] = ()


_SWG_PARAMETERISED_FIELDS = frozenset({
    "nn_SWG", "nn_itend", "nn_write", "nn_stock", "rn_Dt_s",
    "ln_meshmask", "rn_domsiz_m", "rn_dx_m", "rn_tau_pa",
    "rn_modified_grav_m_s2", "rn_rfr_s", "rn_beta_m_s", "rn_f0_s",
    "rn_Uv_m_s", "rn_Lv_m",
})
_SWG_WIND_COSINE_SCALE_M = 2_000_000.0


def validate_swg_namelist(namelist: SwgResolvedNamelist) -> None:
    """Reject any resolved SWE selection outside the transcribed SWG program."""
    unsupported = {
        name: (getattr(SWG_NAMELIST, name), getattr(namelist, name))
        for name in SwgResolvedNamelist._fields
        if name not in _SWG_PARAMETERISED_FIELDS
        and getattr(namelist, name) != getattr(SWG_NAMELIST, name)
    }
    if unsupported:
        raise ValueError(f"unsupported SWG namelist values: {unsupported}")
    positive_ints = ("nn_SWG", "nn_itend", "nn_write")
    if any(type(getattr(namelist, name)) is not int
           or getattr(namelist, name) <= 0 for name in positive_ints):
        raise ValueError("SWG nn_SWG, nn_itend, and nn_write must be positive integers")
    if type(namelist.nn_stock) is not int or namelist.nn_stock < 0:
        raise ValueError("SWG nn_stock must be a non-negative integer")
    if type(namelist.ln_meshmask) is not bool:
        raise ValueError("SWG ln_meshmask must be a boolean")
    positive_floats = (
        "rn_Dt_s", "rn_domsiz_m", "rn_dx_m", "rn_modified_grav_m_s2",
        "rn_Uv_m_s", "rn_Lv_m",
    )
    real_fields = positive_floats + (
        "rn_tau_pa", "rn_rfr_s", "rn_beta_m_s", "rn_f0_s")
    if any(isinstance(getattr(namelist, name), bool)
           or not isinstance(getattr(namelist, name), (int, float))
           for name in real_fields):
        raise ValueError(f"SWG real values required for {real_fields}")
    if any(not math.isfinite(float(getattr(namelist, name)))
           or float(getattr(namelist, name)) <= 0.0 for name in positive_floats):
        raise ValueError(f"SWG positive finite values required for {positive_floats}")
    finite_nonnegative = ("rn_tau_pa", "rn_rfr_s", "rn_beta_m_s", "rn_f0_s")
    if any(not math.isfinite(float(getattr(namelist, name)))
           or float(getattr(namelist, name)) < 0.0 for name in finite_nonnegative):
        raise ValueError(
            f"SWG finite non-negative values required for {finite_nonnegative}")


def swg_horizontal_coordinates(
        namelist: SwgResolvedNamelist | None = None,
) -> dict[str, np.ndarray]:
    """Transcribe compiled ``usrdef_nam/hgr`` for a resolved SWG namelist."""
    nl = SWG_NAMELIST if namelist is None else namelist
    validate_swg_namelist(nl)
    if nl.rn_theta_deg != 0.0:
        raise ValueError("SWG round-1 card transcribes rn_theta = 0 only")
    spacing = nl.rn_dx_m / float(nl.nn_SWG)       # usrdef_nam.f90:154
    zgl = nl.rn_domsiz_m + 2.0 * nl.nn_gc * spacing
    n = math.ceil(zgl / spacing)                   # usrdef_nam.f90:159-160
    # usrdef_hgr.f90:110-116, for theta=0: zlam1=zphi1=50 km and ANINT
    # is exact because the ratio is the integer two.
    origin = round((0.5 * zgl - 0.5 * nl.rn_domsiz_m) / spacing) * spacing
    # mesh_mask/restarts expose NEMO's data domain, which removes nn_hls=2
    # computational halo rows from each side.  In usrdef_hgr.f90:125-126 the
    # first written point is therefore local ji=jj=3: zim05=zjm05=1.5 and
    # zim1=zjm1=2.0 (ocean.output:150-166 reports jpi=88, data domain 84).
    centre = (np.arange(n, dtype=np.float64) + 1.5) * spacing - origin
    face = (np.arange(n, dtype=np.float64) + 2.0) * spacing - origin
    glamt = np.broadcast_to(centre[None, :], (n, n)).copy()
    glamu = np.broadcast_to(face[None, :], (n, n)).copy()
    gphit = np.broadcast_to(centre[:, None], (n, n)).copy()
    gphiv = np.broadcast_to(face[:, None], (n, n)).copy()
    ff_t = nl.rn_f0_s + nl.rn_beta_m_s * np.abs(gphit)
    ff_f = nl.rn_f0_s + nl.rn_beta_m_s * np.abs(gphiv)
    return {
        "ni": n, "nj": n, "spacing_m": spacing,
        "glamt": glamt, "glamu": glamu,
        "glamv": glamt.copy(), "glamf": glamu.copy(),
        "gphit": gphit, "gphiu": gphit.copy(),
        "gphiv": gphiv, "gphif": gphiv.copy(),
        "ff_t": ff_t, "ff_f": ff_f,
    }


def swg_wet_mask(
        source: dict[str, np.ndarray] | None = None, *,
        namelist: SwgResolvedNamelist | None = None,
) -> np.ndarray:
    """Transcribe SWG_DG ``usrdef_zgr.F90:195-206`` basin limits."""
    nl = SWG_NAMELIST if namelist is None else namelist
    validate_swg_namelist(nl)
    src = source or swg_horizontal_coordinates(nl)
    lower_m = 10_000.0
    upper_m = nl.rn_domsiz_m + lower_m
    wet = ((src["gphiv"] > lower_m) & (src["gphiv"] < upper_m)
           & (src["glamu"] > lower_m) & (src["glamu"] < upper_m))
    neighbours = (np.roll(wet, 1, 0).astype(int) + np.roll(wet, -1, 0)
                  + np.roll(wet, 1, 1) + np.roll(wet, -1, 1))
    return (wet & (neighbours > 1)).astype(np.float64)


def swg_surface_wind(
        namelist: SwgResolvedNamelist | None = None,
        source: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compiled ``usrdef_sbc.F90:84-91`` U/V stresses."""
    nl = SWG_NAMELIST if namelist is None else namelist
    validate_swg_namelist(nl)
    src = source or swg_horizontal_coordinates(nl)
    theta_rad = np.deg2rad(np.float64(nl.rn_theta_deg))
    cosine = np.cos(
        np.float64(np.pi) * src["gphit"]
        / np.float64(_SWG_WIND_COSINE_SCALE_M))
    tau_u = (-np.float64(nl.rn_tau_pa) * np.cos(theta_rad) * cosine)
    tau_v = (np.float64(nl.rn_tau_pa) * np.sin(theta_rad) * cosine)
    return tau_u, tau_v


def _swg_coriolis_arrays(
        nl: SwgResolvedNamelist, src: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return model-layout U/V arrays from NEMO's native T/F statements."""
    n, spacing = src["ni"], src["spacing_m"]
    south_y = float(src["gphiv"][0, 0]) - spacing
    f_v = np.concatenate([
        np.full((1, n), nl.rn_f0_s + nl.rn_beta_m_s * abs(south_y)),
        src["ff_f"],
    ], axis=0)
    f_u = np.concatenate([src["ff_t"], src["ff_t"][:, -1:]], axis=1)
    return f_u, f_v


def build_swg_card(
        namelist: SwgResolvedNamelist | None = None,
) -> NEMOTestcaseCard:
    """One SWG card parameterised by its resolved namelist."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks

    nl = SWG_NAMELIST if namelist is None else namelist
    validate_swg_namelist(nl)
    src = swg_horizontal_coordinates(nl)
    wet_np = swg_wet_mask(src, namelist=nl)
    wet = jnp.asarray(wet_np, dtype=jnp.float64)
    n, spacing = src["ni"], src["spacing_m"]
    grid = create_beta_plane_cgrid_geometry(
        n, n, dx_m=spacing, dy_m=spacing, f0=0.0, beta=0.0,
        x_origin_m=float(src["glamt"][0, 0]) - 0.5 * spacing,
        y_origin_m=float(src["gphit"][0, 0]) - 0.5 * spacing,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        cartesian_pseudo_lat=True, dtype=jnp.float64,
    )
    # Native NEMO V/F rows map to model v rows 1..n.  The extra south face is
    # a model-layout record, evaluated from the same |y| statement.
    f_u, f_v = _swg_coriolis_arrays(nl, src)
    grid = grid._replace(
        f_T=jnp.asarray(src["ff_t"]), f_u=jnp.asarray(f_u),
        f_v=jnp.asarray(f_v), ff_f=jnp.asarray(src["ff_f"]),
    )

    native = (n, n, 1)
    thickness = np.full(native, 500.0)
    layer_thickness = thickness[..., 0]
    tmask = wet_np[..., None]
    # The shared builder uses the model's west/south redundant-face layout.
    # Its native NEMO U/V records are columns/rows 1..n respectively.
    u_faces, v_faces = compute_face_masks(wet, grid)
    u_wet = np.asarray(u_faces[:, 1:])
    v_wet = np.asarray(v_faces[1:, :])
    umask = u_wet[..., None]
    vmask = v_wet[..., None]
    fe3mask = np.asarray(nemo_fe3mask_from_tmask(jnp.asarray(tmask)))
    # domain.f90:211-218 first builds 500*vmask(i,j)*vmask(i+1,j), applies
    # the closed-box F-point lbc, and only then adds 500*ssfmask for SWE.
    # Thus wet interior F points carry 1000 m while their first coastal halo
    # carries 500 m; that halo is consumed by the next RK stage's ENS stencil.
    hf_base = v_wet * np.roll(v_wet, -1, axis=1)
    wet_j, wet_i = np.where(wet_np > 0.5)
    west, east = int(wet_i.min() - 1), int(wet_i.max())
    south, north = int(wet_j.min() - 1), int(wet_j.max())
    hf_base[:, west] = hf_base[:, west + 1]
    hf_base[:, east] = hf_base[:, east - 1]
    hf_base[south, :] = hf_base[south + 1, :]
    hf_base[north, :] = hf_base[north - 1, :]
    metric = np.full((n, n), spacing)
    area = metric * metric
    operands = NemoEENBarotropicOperands(
        ff_f=src["ff_f"], e3u_0=thickness, e3v_0=thickness,
        e3f_0=thickness, umask=umask, vmask=vmask,
        fmask=fe3mask, fe3mask=fe3mask,
        hu_0=layer_thickness * u_wet, hv_0=layer_thickness * v_wet,
        hf_0=layer_thickness * hf_base + layer_thickness * fe3mask[..., 0],
        e1t=metric, e2t=metric, e1u=metric, e2u=metric,
        e1v=metric, e2v=metric, e1f=metric, e2f=metric,
    )
    z_ref = create_z_star_from_thicknesses(
        jnp.asarray(thickness[0, 0]),
        t_depth_ref_m=np.cumsum(thickness[0, 0]) - 0.5 * thickness[0, 0],
        nemo_gdept_0_m=0.5 * thickness,
        nemo_gdepw_0_m=np.zeros(native),
        nemo_e3t_0_m=thickness, nemo_e3w_0_m=thickness,
        nemo_hu_0_m=layer_thickness * u_wet,
        nemo_hv_0_m=layer_thickness * v_wet,
        nemo_e1e2t_m=area, nemo_e1e2u_m=area, nemo_e1e2v_m=area,
        nemo_e2u_m=metric, nemo_e1v_m=metric,
        nemo_een_barotropic_m=operands, allow_single_level=True,
    )
    z_coord = create_full_step_coordinate(
        z_ref, jnp.where(wet > 0.0, 0, -1))
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord, T_water_init_C=0.0, T_deep=0.0, S_uniform=0.0,
        H_max=float(thickness[0, 0, 0]), land_mask_override=wet,
        H_bathy_override=layer_thickness * wet,
        nemo_prognostic_barotropic_velocity=True,
    )
    base = _model_config(
        barotropic_time_filter="nemo_ab3am4", n_barotropic_substeps=1,
        nemo_barotropic_filter_alpha=nl.rn_bt_alpha,
        bbl_adv_option=0, bbl_gamma_s=0.0,
        bbl_diffusive_option=0, bbl_aht_m2_s=0.0,
        whole_step_identity="gyre_vector_ene_c2",
        tke_langmuir_evaluation="nemo_literal",
    )
    cc = NEMO_CONSTANTS_CONFIG._replace(g=nl.rn_modified_grav_m_s2)
    physics = base.physics._replace(
        constants=cc,
        vertical_mixing=base.physics.vertical_mixing._replace(scheme="none"),
        convection=base.physics.convection._replace(scheme="none"),
    )
    constant_ahm = 0.5 * nl.rn_Uv_m_s * nl.rn_Lv_m
    config = base._replace(
        constants=cc, physics=physics, tracer_advection="none", K_h=0.0,
        implicit_vertical_mixing=False, A_v=0.0, K_v=0.0, gm_redi=None,
        outer_integrator="swe_rk3", zdf_drag_in_matrix=False,
        barotropic_drag_substep=False,
        vorticity_scheme=ENSVorticityConfig(
            scheme="ens_total", ln_dynvor_msk=nl.ln_dynvor_msk),
        coriolis_scheme="explicit_ab2",
        een_e3f_scheme="nemo_avg4", een_metric_weighting="nemo",
        een_q_boundary="nemo_live",
        lateral_viscosity_operator="nemo_div_curl",
        lateral_viscosity_mask_levels="surface",
        lateral_viscosity_e3_weighting="nemo_e3",
        lateral_viscosity_coefficient_source="nemo_constant",
        lateral_viscosity=base.lateral_viscosity._replace(A_h=constant_ahm),
        # stprk3.f90:325-328 applies rn_rfr to the whole-step before velocity.
        bottom_drag=base.bottom_drag._replace(bottom_drag_r=nl.rn_rfr_s),
        meridionally_periodic=False,
    )
    recipe = NEMORecipe(config, config.physics, grid, z_coord, wet, state)
    card = NEMOTestcaseCard(
        "SWG-zco", recipe, nl.rn_Dt_s, nl.nn_itend, 1, 0, 0, 0.0, 0.0,
        surface_boundary_condition="swg_analytic_wind",
        surface_input_operator="swe_stage3",
        unmeasured_features=SWG_UNMEASURED,
        resolved_namelist=nl,
    )
    _validate_swg_card(card, nl)
    return card


def _validate_swg_card(
        card: NEMOTestcaseCard,
        namelist: SwgResolvedNamelist | None = None,
) -> None:
    nl = card.resolved_namelist if namelist is None else namelist
    if not isinstance(nl, SwgResolvedNamelist):
        raise ValueError("SWG-zco must retain its resolved namelist")
    if card.resolved_namelist != nl:
        raise ValueError("SWG-zco resolved namelist provenance drifted")
    validate_swg_namelist(nl)
    if card.unmeasured_features != SWG_UNMEASURED:
        raise ValueError("SWG-zco must declare exactly SWG_UNMEASURED")
    if card.dt_s <= 0.0 or card.n_steps <= 0 or card.dummy_bottom_records != 1:
        raise ValueError("SWG-zco run length or vertical record count drifted")
    if (card.dt_s, card.n_steps) != (nl.rn_Dt_s, nl.nn_itend):
        raise ValueError("SWG-zco does not carry its resolved namelist clock")
    if card.j_periodic or card.recipe.model_config.meridionally_periodic:
        raise ValueError("SWG-zco is closed in both horizontal directions")
    if (card.recipe.model_config.constants.g != nl.rn_modified_grav_m_s2
            or card.recipe.model_config.physics.constants.g
            != nl.rn_modified_grav_m_s2):
        raise ValueError("SWG-zco must carry rn_modified_grav as model g")
    if (card.recipe.model_config.constants.g
            != card.recipe.model_config.physics.constants.g):
        raise ValueError("SWG-zco dynamics and physics gravity constants differ")
    if card.recipe.model_config.outer_integrator != "swe_rk3":
        raise ValueError("SWG-zco must select the SWE RK3 stage dispatcher")
    vor = card.recipe.model_config.vorticity_scheme
    if (not isinstance(vor, ENSVorticityConfig)
            or vor.scheme != "ens_total"
            or vor.ln_dynvor_msk is not nl.ln_dynvor_msk
            or card.recipe.model_config.coriolis_scheme != "explicit_ab2"
            or card.recipe.model_config.een_e3f_scheme != "nemo_avg4"
            or card.recipe.model_config.een_metric_weighting != "nemo"
            or card.recipe.model_config.een_q_boundary != "nemo_live"):
        raise ValueError("SWG-zco must select compiled vor_ens total vorticity")
    if (card.recipe.model_config.lateral_viscosity_operator != "nemo_div_curl"
            or card.recipe.model_config.lateral_viscosity_e3_weighting != "nemo_e3"
            or card.recipe.model_config.lateral_viscosity_coefficient_source
            != "nemo_constant"):
        raise ValueError("SWG-zco must select the compiled constant LDF branch")
    if card.recipe.model_config.lateral_viscosity.A_h != (
            0.5 * nl.rn_Uv_m_s * nl.rn_Lv_m):
        raise ValueError("SWG-zco must state 0.5*rn_Uv*rn_Lv")
    if card.recipe.model_config.bottom_drag.bottom_drag_r != nl.rn_rfr_s:
        raise ValueError("SWG-zco must state the compiled rn_rfr layer drag")
    wet = np.asarray(card.recipe.land_mask)
    if wet.ndim != 2 or not np.any(wet) or np.all(wet):
        raise ValueError("SWG-zco must carry a nonempty closed two-dimensional basin")
    src = swg_horizontal_coordinates(nl)
    expected = swg_wet_mask(src, namelist=nl)
    if wet.shape != expected.shape or not np.array_equal(wet, expected):
        raise ValueError("SWG-zco wet mask differs from its resolved rn_domsiz")
    grid = card.recipe.grid
    spacing = src["spacing_m"]
    f_u, f_v = _swg_coriolis_arrays(nl, src)
    if (not np.array_equal(np.asarray(grid.f_T), src["ff_t"])
            or not np.array_equal(np.asarray(grid.ff_f), src["ff_f"])
            or not np.array_equal(np.asarray(grid.f_u), f_u)
            or not np.array_equal(np.asarray(grid.f_v), f_v)
            or (grid.n_lat, grid.n_lon) != (src["nj"], src["ni"])
            or any(not np.all(np.asarray(getattr(grid, name)) == spacing)
                   for name in ("dx_T", "dy_T", "dx_u", "dy_u",
                                "dx_v", "dy_v"))
            or not np.all(np.asarray(grid.area_T) == spacing * spacing)
            or not np.all(np.asarray(grid.area_q) == spacing * spacing)):
        raise ValueError("SWG-zco grid differs from resolved dx/beta/f0 geometry")
    if int(card.recipe.z_coord.n_levels) != 1:
        raise ValueError("SWG-zco must carry one executed 500 m layer")



# Keep the legacy validator statements at their citation-pinned source lines.
# The SWG round-1 extension is appended below those statements and wraps the
# existing dispatcher without changing any prior case branch.
_validate_pre_swg_testcase_card = validate_nemo_testcase_card


def validate_nemo_testcase_card(card: NEMOTestcaseCard) -> None:
    if card.case == "SWG-zco":
        # The SWG branch returns before the legacy validator, so the
        # certification-policy precondition every card shares is restated here.
        if card.transcendentals != "libm":
            raise ValueError(
                f"{card.case} requires scalar-libm certification "
                f"transcendentals, got {card.transcendentals!r}")
        _validate_swg_card(card)
        return
    _validate_pre_swg_testcase_card(card)
# ---------------------------------------------------------------------------
# ORCA2G1 (grid ladder rung G1, DECISION 117): the TSUNAMI program on ORCA2's
# horizontal grid -- T-pivot north fold, cyclic east-west, ORCA2's coast --
# over a FLAT 100 m bottom with ONE wet level.  The geometry is read from the
# tools/DOMAINcfg-produced ``domain_cfg.nc`` and every program selector from
# the deck's ``namelist_cfg``; nothing here is a default.
#
# The bump centre is the Fortran PARAMETER pair of the case's
# ``usrdef_istate.F90`` (np_g1_ji0, np_g1_jj0), inner-global one-based.
_ORCA2G1_BUMP_JI = 51
_ORCA2G1_BUMP_JJ = 74
_ORCA2G1_T_C = 20.0            # usrdef_istate.F90: pts(:,:,:,jp_tem)
_ORCA2G1_S_PSU = 30.0          # usrdef_istate.F90: pts(:,:,:,jp_sal)
# The card is transcribed, not measured: no NEMO record is admitted yet and
# the one-level step is unproven on this branch.
ORCA2G1_UNMEASURED: tuple[str, ...] = (
    "g1_record_not_admitted",
    "one_wet_level_step",
)
# The ONE program this card transcribes.  A deck that states anything else is
# refused: the card has no arm for it.
_ORCA2G1_REQUIRED_SWITCHES: dict[str, object] = {
    "namcfg.ln_read_cfg": True,
    "namtsd.ln_tsd_init": False, "namtsd.ln_tsd_dmp": False,
    "namsbc.ln_usr": True, "namsbc.ln_flx": False, "namsbc.ln_blk": False,
    "namsbc.ln_abl": False, "namsbc.ln_cpl": False, "namsbc.nn_ice": 0,
    "namsbc.ln_traqsr": False, "namsbc.ln_ssr": False, "namsbc.ln_rnf": False,
    "namsbc.nn_fwb": 0, "namsbc.ln_apr_dyn": False, "namsbc.ln_wave": False,
    "namberg.ln_icebergs": False, "namisf.ln_isf": False,
    "namlbc.rn_shlat": 2.0,
    "namdrg.ln_drg_off": True,
    "nambbc.ln_trabbc": False, "nambbl.ln_trabbl": False,
    "nameos.ln_eos80": True, "nameos.ln_teos10": False, "nameos.ln_seos": False,
    "namtra_adv.ln_traadv_off": True, "namtra_adv.ln_traadv_fct": False,
    "namtra_adv.ln_traadv_cen": False, "namtra_adv.ln_traadv_mus": False,
    "namtra_adv.ln_traadv_ubs": False, "namtra_adv.ln_traadv_qck": False,
    "namtra_ldf.ln_traldf_off": True, "namtra_mle.ln_mle": False,
    "namtra_eiv.ln_ldfeiv": False, "namtra_dmp.ln_tradmp": False,
    "namdyn_adv.ln_dynadv_off": True, "namdyn_adv.ln_dynadv_vec": False,
    "namdyn_adv.ln_dynadv_cen2": False, "namdyn_adv.ln_dynadv_up3": False,
    "namdyn_vor.ln_dynvor_een": True, "namdyn_vor.nn_e3f_typ": 0,
    "namdyn_hpg.ln_hpg_sco": True,
    "namdyn_spg.ln_dynspg_ts": True, "namdyn_spg.ln_bt_fw": True,
    "namdyn_spg.nn_bt_flt": 3, "namdyn_spg.ln_bt_auto": True,
    "namdyn_ldf.ln_dynldf_off": True,
    "namzdf.ln_zdfcst": True, "namzdf.ln_zdftke": False,
    "namzdf.ln_zdfevd": False, "namzdf.ln_zdfddm": False,
    "namzdf.ln_zdfiwm": False, "namzdf.ln_zad_aimp": False,
    "namzdf.nn_avb": 0, "namzdf.nn_havtb": 0,
}


class ORCA2G1Deck(NamedTuple):
    """The G1 deck's data values; its switches are checked on read."""

    rn_Dt_s: float
    nn_itend: int
    nn_fsbc: int
    rn_bt_cmax: float
    rn_bt_alpha: float
    rn_avm0_m2_s: float
    rn_avt0_m2_s: float


def _orca2g1_namelist_values(path: Path) -> dict[str, object]:
    """``group.key`` -> typed value of every assignment in a namelist."""

    def typed(text: str) -> object:
        low = text.lower()
        if low in (".true.", ".false."):
            return low == ".true."
        for cast in (int, float):
            try:
                return cast(low.replace("d", "e"))
            except ValueError:
                continue
        return text

    found: dict[str, object] = {}
    group = None
    for raw in Path(path).read_text().splitlines():
        line = raw.split("!", 1)[0].strip()
        if line.startswith("&"):
            group = line[1:].split()[0].lower()
        elif line == "/":
            group = None
        elif group and "=" in line:
            key, value = line.split("=", 1)
            name = f"{group}.{key.strip().lower()}"
            if name in found:
                raise ValueError(f"{path}: {name} is assigned twice")
            found[name] = typed(value.strip().rstrip(",").strip())
    return found


def read_orca2g1_deck(deck_root: str | Path) -> ORCA2G1Deck:
    """Read ``namelist_cfg`` and refuse any switch the card has no arm for."""

    path = Path(deck_root) / "namelist_cfg"
    values = _orca2g1_namelist_values(path)
    for name, want in _ORCA2G1_REQUIRED_SWITCHES.items():
        if name not in values:
            raise ValueError(f"ORCA2G1 deck does not state {name}")
        if values[name] != want or type(values[name]) is not type(want):
            raise ValueError(
                f"ORCA2G1 deck states {name} = {values[name]!r}; the card "
                f"transcribes only {want!r}")
    data = {
        "rn_Dt_s": ("namdom.rn_dt", float),
        "nn_itend": ("namrun.nn_itend", int),
        "nn_fsbc": ("namsbc.nn_fsbc", int),
        "rn_bt_cmax": ("namdyn_spg.rn_bt_cmax", float),
        "rn_bt_alpha": ("namdyn_spg.rn_bt_alpha", float),
        "rn_avm0_m2_s": ("namzdf.rn_avm0", float),
        "rn_avt0_m2_s": ("namzdf.rn_avt0", float),
    }
    fields = {}
    for field, (name, kind) in data.items():
        if name not in values:
            raise ValueError(f"ORCA2G1 deck does not state {name}")
        value = values[name]
        if kind is int and type(value) is not int:
            raise ValueError(f"ORCA2G1 deck {name} = {value!r} is not an integer")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"ORCA2G1 deck {name} = {value!r} is not a number")
        fields[field] = kind(value)
    deck = ORCA2G1Deck(**fields)
    if deck.nn_itend % deck.nn_fsbc:
        raise ValueError("ORCA2G1 nn_itend must be a multiple of nn_fsbc")
    return deck


def _orca2g1_auto_substeps(dom: dict[str, np.ndarray], deck: ORCA2G1Deck) -> int:
    """``ln_bt_auto``: nn_e on the file's own ht_0, e1t, e2t
    (dynspg_ts.f90:1049-1062)."""

    wet = dom["bottom_level"] > 0
    ht_0 = np.sum(dom["e3t_0"] * wet[..., None], axis=-1)
    zcu2 = ht_0 * (dom["e1t"] ** -2 + dom["e2t"] ** -2)
    return nemo_auto_substeps(
        deck.rn_Dt_s, 1.0, float(np.max(zcu2)),
        float(NEMO_CONSTANTS_CONFIG.g), cmax=deck.rn_bt_cmax)

def orca2g1_initial_ssh(glamt_deg, gphit_deg, surface_tmask) -> np.ndarray:
    """The case's ``usr_def_istate_ssh``: TSUNAMI's bump at (ji,jj) = (51,74).

    ``zdist`` is the degree distance to the centre T point with the longitude
    difference wrapped by Fortran ``ANINT``; ``zmax = MAXVAL(zdist)/20`` and
    ``ssh = 0.1*COS(zdist/zmax*rpi*0.5)*tmask`` inside it are TSUNAMI's
    statements (tests/TSUNAMI/MY_SRC/usrdef_istate.F90:94-102).
    """

    glamt = np.asarray(glamt_deg, dtype=np.float64)
    gphit = np.asarray(gphit_deg, dtype=np.float64)
    j0, i0 = _ORCA2G1_BUMP_JJ - 1, _ORCA2G1_BUMP_JI - 1
    dlam = glamt - glamt[j0, i0]
    turns = dlam / 360.0
    dlam = dlam - 360.0 * np.trunc(turns + np.copysign(0.5, turns))   # ANINT
    zdist = np.sqrt(dlam ** 2 + (gphit - gphit[j0, i0]) ** 2)
    zmax = np.max(zdist) / 20.0
    ssh = np.zeros_like(zdist)
    inside = zdist <= zmax
    ssh[inside] = 0.1 * np.cos(zdist[inside] / zmax * math.pi * 0.5)
    return ssh * np.asarray(surface_tmask, dtype=np.float64)


def _orca2g1_domain(domain_path: Path) -> dict[str, np.ndarray]:
    """Read the G1 domain file; refuse anything but one wet level."""

    try:
        import netCDF4  # noqa: N813
    except ImportError as exc:
        raise ImportError("netCDF4 is required to build the ORCA2G1 card") from exc
    names2d = ("e1t", "e2t", "e1u", "e2u", "e1v", "e2v", "e1f", "e2f",
               "ff_f", "gphit", "glamt")
    with netCDF4.Dataset(domain_path, "r") as ds:
        def read(name):
            return np.squeeze(np.asarray(ds.variables[name][:], dtype=np.float64))
        out = {name: read(name) for name in names2d}
        e3t_1d, e3w_1d = read("e3t_1d"), read("e3w_1d")
        bottom = np.squeeze(np.asarray(ds.variables["bottom_level"][:])).astype(np.int32)
        raw = {name: read(name) for name in ("e3t_0", "e3u_0", "e3v_0", "e3f_0")}
    if e3t_1d.shape != (2,) or raw["e3t_0"].shape[0] != 2:
        raise ValueError(
            f"ORCA2G1 domain must have jpk = 2 (one wet level), got e3t_1d "
            f"shape {e3t_1d.shape}")
    if bottom.max() != 1 or bottom.min() < 0:
        raise ValueError("ORCA2G1 bottom_level must be 0 (land) or 1 (wet)")
    # Record level jpk is NEMO's masked dummy bottom; the card carries jpkm1.
    out.update(e3t_1d=e3t_1d[:1], e3w_1d=e3w_1d[:1], bottom_level=bottom)
    out.update({name: np.moveaxis(value[:1], 0, -1) for name, value in raw.items()})
    return out


def build_orca2g1_flat_card(deck_root: str | Path) -> NEMOTestcaseCard:
    """ORCA2G1: ORCA2's fold/seam/coast geometry builders on a one-level
    flat domain, running the TSUNAMI program.

    ``deck_root`` holds the case's ``namelist_cfg`` and the DOMAINcfg-produced
    ``domain_cfg.nc``.  Geometry reuses the ORCA2 card's path unchanged
    (``create_tripole_grid``, ``_orca2_masks``, ``nemo_fe3mask_from_tmask``,
    the raw-mesh ``NemoEENBarotropicOperands``); the program is ORCA2's RK3
    identity with the five OFF selections of the admitted OMT-0 rung.
    """

    root = Path(deck_root)
    deck = read_orca2g1_deck(root)
    domain_path = root / "domain_cfg.nc"
    if not domain_path.is_file():
        raise FileNotFoundError(f"missing ORCA2G1 domain file: {domain_path}")
    dom = _orca2g1_domain(domain_path)

    grid = create_tripole_grid(
        domain_path,
        radius=float(NEMO_CONSTANTS_CONFIG.R_earth),
        omega=float(NEMO_CONSTANTS_CONFIG.Omega),
        dtype=jnp.float64,
        min_dx_m=0.0,
        fold_convention="(n_lon-i)%n_lon",     # jperio = 4: T-pivot fold
        use_mesh_coriolis=True,                # ff_f/ff_t are in the file
    )
    # DOMAINcfg writes no strait_shlat, so dommsk.f90:289 skips the override.
    no_strait = np.full(dom["bottom_level"].shape, -1.0)
    tmask, umask, vmask, fmask = _orca2_masks(dom["bottom_level"], no_strait)
    fe3mask = np.asarray(
        nemo_fe3mask_from_tmask(tmask.astype(np.float64), grid=grid),
        dtype=np.float64,
    )
    gdept, gdepw = _orca2_depth_ladder(dom["e3t_1d"], dom["e3w_1d"])
    h_partial = dom["e3t_0"] * tmask
    bathymetry = np.sum(h_partial, axis=-1)
    hu = np.sum(dom["e3u_0"] * umask, axis=-1)
    hv = np.sum(dom["e3v_0"] * vmask, axis=-1)
    hf = np.sum(dom["e3f_0"] * vmask * np.roll(vmask, -1, axis=1), axis=-1)
    hf[-1] = hf[-2, (grid.n_lon - np.arange(grid.n_lon) - 1) % grid.n_lon]
    operands = NemoEENBarotropicOperands(
        ff_f=dom["ff_f"],
        e3u_0=dom["e3u_0"], e3v_0=dom["e3v_0"], e3f_0=dom["e3f_0"],
        umask=umask.astype(np.float64), vmask=vmask.astype(np.float64),
        fmask=fmask, fe3mask=fe3mask,
        hu_0=hu, hv_0=hv, hf_0=hf,
        e1t=dom["e1t"], e2t=dom["e2t"], e1u=dom["e1u"], e2u=dom["e2u"],
        e1v=dom["e1v"], e2v=dom["e2v"], e1f=dom["e1f"], e2f=dom["e2f"],
    )
    z_ref = create_z_star_from_thicknesses(
        dom["e3t_1d"],
        t_depth_ref_m=gdept,
        nemo_gdept_0_m=np.broadcast_to(gdept, h_partial.shape),
        nemo_gdepw_0_m=np.broadcast_to(gdepw, h_partial.shape),
        nemo_e3t_0_m=dom["e3t_0"],
        nemo_e3w_0_m=np.broadcast_to(dom["e3w_1d"], h_partial.shape),
        nemo_hu_0_m=hu, nemo_hv_0_m=hv,
        nemo_e1e2t_m=dom["e1t"] * dom["e2t"],
        nemo_e1e2u_m=dom["e1u"] * dom["e2u"],
        nemo_e1e2v_m=dom["e1v"] * dom["e2v"],
        nemo_e2u_m=dom["e2u"], nemo_e1v_m=dom["e1v"],
        nemo_een_barotropic_m=operands,
        allow_single_level=True,               # jpk = 2: one wet level
    )
    z_coord = create_partial_cell_coordinate(
        z_ref, bathymetry, bottom_index_rule="nemo_tpoint"
    )._replace(
        h_partial=jnp.asarray(h_partial, dtype=jnp.float64),
        bottom_level=jnp.asarray(dom["bottom_level"] - 1, dtype=jnp.int32),
        is_active=jnp.asarray(tmask), nemo_r3t_stored_product=True,
        nemo_stage_faces_raw_mesh=True,
        nemo_e3t_0=jnp.asarray(dom["e3t_0"], dtype=jnp.float64),
        nemo_bbl_e3u_0=jnp.asarray(dom["e3u_0"], dtype=jnp.float64),
        nemo_bbl_e3v_0=jnp.asarray(dom["e3v_0"], dtype=jnp.float64),
    )

    surface_wet = tmask[..., 0]
    ssh = orca2g1_initial_ssh(dom["glamt"], dom["gphit"], surface_wet)
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord,
        T_water_init_C=0.0, T_deep=0.0, S_uniform=0.0,
        H_max=float(np.max(bathymetry)),
        land_mask_override=surface_wet,
        H_bathy_override=bathymetry,
        nemo_prognostic_barotropic_velocity=True,
    )
    wet3 = tmask.astype(np.float64)
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(_ORCA2G1_T_C * wet3, dtype=jnp.float64)),
        S=state.S.replace(data=jnp.asarray(_ORCA2G1_S_PSU * wet3, dtype=jnp.float64)),
        eta=state.eta.replace(data=jnp.asarray(ssh, dtype=jnp.float64)),
    )

    base = _model_config(
        barotropic_time_filter="nemo_ab3am4",          # nn_bt_flt = 3
        nemo_barotropic_filter_alpha=deck.rn_bt_alpha,  # required card field
        n_barotropic_substeps=_orca2g1_auto_substeps(dom, deck),  # ln_bt_auto = T
        bbl_adv_option=0, bbl_gamma_s=0.0,
        bbl_diffusive_option=0, bbl_aht_m2_s=0.0,       # ln_trabbl = F
        whole_step_identity="orca2_vector_een_c2",
        tke_langmuir_evaluation="vectorized",
    )
    vertical = base.physics.vertical_mixing
    vertical = vertical._replace(
        scheme="constant",                              # ln_zdfcst
        constant=vertical.constant._replace(
            A_v=deck.rn_avm0_m2_s, K_v=deck.rn_avt0_m2_s, lat_dependent=False),
        iwm=vertical.iwm._replace(enabled=False, require_forcing_maps=False),
        ddm=vertical.ddm._replace(enabled=False),
        vmix_background_mode="additive",
    )
    physics = base.physics._replace(
        vertical_mixing=vertical,
        shortwave_penetration=None,                     # ln_traqsr = F
        mle=None,                                       # ln_mle = F
        # ln_zdfevd = F: the ORCA2 identity carries ORCA2's enhanced
        # vertical diffusion, which this deck switches off.
        convection=base.physics.convection._replace(scheme="none"),
    )
    model_config = base._replace(
        A_v=0.0, K_v=0.0, physics=physics,
        runoff_depth_spread_m=0.0, runoff_depth_spread_map=None,
        # ln_dynadv_OFF -> np_LIN_dyn (dynadv.f90:185).
        momentum_advection="flux_form",
        momentum_flux_scheme="none", vertical_momentum_scheme="none",
        adaptive_implicit_vertadv=False,
        vorticity_scheme="een_planetary", een_fold_image_v_row=True, rk3_stage1_ssh_nemo_literal=True, rk3_stage1_rhs_nemo_literal=True, rk3_stage_velocity_written_order=True, een_vorticity_written_order=True, zdf_barotropic_removal_nemo_literal=True, rk3_fold_exchange_top_v_row=True, rk3_stage_r3f_nemo_literal=True, rk3_stage_r3t_nemo_literal=True, nemo_eos_gdept_rounded_product=True, rk3_stage_r3uv_nemo_literal=True, barotropic=base.barotropic._replace(barotropic_fold_top_v_face_ssh=True, barotropic_flux_update_nemo_literal=True, barotropic_substep_dt_nemo_literal=True, barotropic_entry_depth_nemo_literal=True, barotropic_een_ratio_fold_exchange=True, barotropic_een_fe3mask_pivot_row=True, barotropic_een_ratio_written_order=True),  # noqa: E501
        tracer_advection="none",                        # traadv.f90:444
        lateral_viscosity=base.lateral_viscosity._replace(A_h=0.0),
        K_h=0.0, K_bih=0.0,                             # ln_traldf_OFF
        bottom_drag=base.bottom_drag._replace(          # ln_drg_OFF
            bottom_drag_scheme="legacy", bottom_drag_r=0.0,
            bottom_drag_bg_velocity=0.0, bottom_drag_bbl_thickness=0.0),
        zdf_drag_in_matrix=False, barotropic_drag_substep=False,
        gm_redi=None)
    recipe = NEMORecipe(
        model_config=model_config,
        physics_config=physics,
        grid=grid,
        z_coord=z_coord,
        land_mask=jnp.asarray(surface_wet, dtype=jnp.float64),
        initial_state=state,
    )
    card = NEMOTestcaseCard(
        "ORCA2G1-flat", recipe, deck.rn_Dt_s, deck.nn_itend, 1, 0, 0, 0.0, 0.0,
        surface_boundary_condition="none",
        surface_input_operator="none",
        unmeasured_features=ORCA2G1_UNMEASURED,
        icebergs_enabled=False,
        iceberg_inputs=(),
    )
    validate_orca2g1_flat_card(card, root)
    return card


def _orca2g1_selector_failures(card: NEMOTestcaseCard) -> list[str]:
    """The G1 program selectors that need no deck: which ones moved."""

    cfg = card.recipe.model_config
    lv = cfg.lateral_viscosity
    vm = cfg.physics.vertical_mixing
    state = card.recipe.initial_state
    bt = cfg.barotropic
    checks = {
        "unmeasured": card.unmeasured_features == ORCA2G1_UNMEASURED,
        "transcendentals": card.transcendentals == "libm",
        # The NEMO-literal split-explicit identity every certified card holds
        # (the shared validator's own rows; it does not know this card yet).
        "barotropic_identity": (
            bt.barotropic_face_depth, bt.barotropic_continuity_evaluation,
            bt.barotropic_transport_accumulation_evaluation,
            bt.barotropic_seed_face_depth, bt.barotropic_seed_evaluation,
            bt.barotropic_pgf_evaluation, bt.nemo_prognostic_barotropic_state,
            bt.barotropic_diffusion_alpha, bt.barotropic_reconcile_target,
        ) == ("nemo_ssh_avg", "nemo_literal", "nemo_literal", "nemo_ssh_avg",
              "nemo_literal", "nemo_literal", True, 0.0, "velocity_avg"),
        "ln_hpg_sco": cfg.pgf_scheme == "nemo_sco",
        "zdf_literal": cfg.zdf_implicit_solver_evaluation == "nemo_literal",
        "wall_fill": bool(cfg.tracer_wall_neumann_fill),
        "ln_eos80": cfg.eos == "nemo_eos80",
        "nn_bt_flt=3": cfg.barotropic.barotropic_time_filter == "nemo_ab3am4",
        "ln_dynadv_OFF": (cfg.momentum_advection, cfg.momentum_flux_scheme,
                          cfg.vertical_momentum_scheme) == ("flux_form", "none", "none"),
        "ln_dynvor_een": (cfg.vorticity_scheme, cfg.een_fold_image_v_row) == ("een_planetary", True), "zhvp2_e fold row": cfg.barotropic.barotropic_fold_top_v_face_ssh is True, "ua_e flux form": cfg.barotropic.barotropic_flux_update_nemo_literal is True, "rDt_e": cfg.barotropic.barotropic_substep_dt_nemo_literal is True, "hu_e entry": cfg.barotropic.barotropic_entry_depth_nemo_literal is True, "r3 fold exchange": cfg.barotropic.barotropic_een_ratio_fold_exchange is True, "fe3mask pivot row": cfg.barotropic.barotropic_een_fe3mask_pivot_row is True, "r3 written order": cfg.barotropic.barotropic_een_ratio_written_order is True, "r3t stored product": card.recipe.z_coord.nemo_r3t_stored_product is True, "stage-1 ssh": cfg.rk3_stage1_ssh_nemo_literal is True, "stage-1 Krhs": cfg.rk3_stage1_rhs_nemo_literal is True, "stage velocity order": cfg.rk3_stage_velocity_written_order is True, "vor_een order": cfg.een_vorticity_written_order is True, "dyn_zdf residual": cfg.zdf_barotropic_removal_nemo_literal is True, "vv(Kaa) fold exchange": cfg.rk3_fold_exchange_top_v_row is True, "stage r3f": cfg.rk3_stage_r3f_nemo_literal is True, "stage r3t": cfg.rk3_stage_r3t_nemo_literal is True, "eos gdept": cfg.nemo_eos_gdept_rounded_product is True, "stage r3u/r3v": cfg.rk3_stage_r3uv_nemo_literal is True,  # noqa: E501
        "ln_traadv_OFF": cfg.tracer_advection == "none",
        "ln_dynldf_OFF": all(getattr(lv, name) == 0.0 for name in (
            "A_h", "B_h", "C_smag", "C_smag_lap", "C_leith")),
        "ln_traldf_OFF": cfg.K_h == 0.0 and cfg.K_bih == 0.0 and cfg.gm_redi is None,
        "ln_drg_OFF": (cfg.bottom_drag.bottom_drag_r == 0.0
                       and not cfg.zdf_drag_in_matrix
                       and not cfg.barotropic_drag_substep),
        "ln_zdfcst": (vm.scheme == "constant" and not vm.constant.lat_dependent
                      and not vm.iwm.enabled and not vm.ddm.enabled),
        "ln_zad_Aimp=F": not cfg.adaptive_implicit_vertadv,
        "ln_zdfevd=F": cfg.physics.convection.scheme == "none",
        "nn_e3f_typ=0": cfg.een_e3f_scheme == "nemo_avg4",
        "lateral_mixing_none": cfg.physics.lateral_mixing.scheme == "none",
        "ln_trabbl=F": (cfg.bbl_adv_option, cfg.bbl_diffusive_option) == (0, 0),
        "no_forcing": (card.surface_boundary_condition == "none"
                       and card.surface_input_operator == "none"
                       and cfg.physics.shortwave_penetration is None
                       and cfg.physics.mle is None),
        "no_ice": card.icebergs_enabled is False and card.iceberg_inputs == (),
        "one_wet_level": (np.shape(state.T.data)[-1] == 1
                          and card.dummy_bottom_records == 1),
        "rest": (not np.any(np.asarray(state.u.data))
                 and not np.any(np.asarray(state.v.data))
                 and not np.any(np.asarray(state.uu_b.data))
                 and not np.any(np.asarray(state.vv_b.data))),
    }
    return sorted(name for name, ok in checks.items() if not ok)


def validate_orca2g1_flat_card(card: NEMOTestcaseCard, deck_root: str | Path) -> None:
    """Refuse a G1 card whose selectors or state disagree with its deck."""

    deck = read_orca2g1_deck(deck_root)
    dom = _orca2g1_domain(Path(deck_root) / "domain_cfg.nc")
    cfg = card.recipe.model_config
    vm = cfg.physics.vertical_mixing
    wet = dom["bottom_level"] > 0
    state = card.recipe.initial_state
    grid = card.recipe.grid
    perm_t = (grid.n_lon - np.arange(grid.n_lon)) % grid.n_lon
    checks = {
        "case": card.case == "ORCA2G1-flat",
        "rn_Dt": card.dt_s == deck.rn_Dt_s,
        "nn_itend": card.n_steps == deck.nn_itend,
        "rn_bt_alpha": cfg.barotropic.nemo_barotropic_filter_alpha == deck.rn_bt_alpha,
        "nn_e": cfg.barotropic.n_barotropic_substeps == _orca2g1_auto_substeps(
            dom, deck),
        "rn_avm0/rn_avt0": (vm.constant.A_v, vm.constant.K_v) == (
            deck.rn_avm0_m2_s, deck.rn_avt0_m2_s),
        "domain_shape": np.shape(state.eta.data) == wet.shape,
        "coast": np.array_equal(np.asarray(card.recipe.land_mask) > 0.5, wet),
        "flat_one_level": np.array_equal(
            np.asarray(card.recipe.z_coord.h_partial)[..., 0],
            dom["e3t_0"][..., 0] * wet),
        # jperio = 4 on the de-haloed file: the last T row is the pivot row
        # and is its own image under i -> (n_lon - i) % n_lon.
        "t_fold_mask": np.array_equal(wet[-1], wet[-1][perm_t]),
        "uniform_T": np.array_equal(np.asarray(state.T.data)[..., 0],
                                    _ORCA2G1_T_C * wet),
        "uniform_S": np.array_equal(np.asarray(state.S.data)[..., 0],
                                    _ORCA2G1_S_PSU * wet),
        "bump": np.array_equal(
            np.asarray(state.eta.data),
            orca2g1_initial_ssh(dom["glamt"], dom["gphit"], wet)),
        "bump_centre": float(np.asarray(state.eta.data)[
            _ORCA2G1_BUMP_JJ - 1, _ORCA2G1_BUMP_JI - 1]) == 0.1,
    }
    failed = sorted(name for name, ok in checks.items() if not ok)
    failed += _orca2g1_selector_failures(card)
    if failed:
        raise ValueError(f"ORCA2G1-flat disagrees with its deck: {failed}")


def validate_orca2g1_flat_card_for_execution(
        card: NEMOTestcaseCard, deck_root: str | Path) -> None:
    """Refuse the G1 card until every selected arm is measured.

    G1's validation is deck-bound, so it has its own pair; the shared
    ``validate_nemo_testcase_card`` table does not list this card.
    """
    validate_orca2g1_flat_card(card, deck_root)
    if card.unmeasured_features:
        raise ValueError(
            "ORCA2G1-flat is not execution-ready; unresolved selected arms: "
            + ", ".join(card.unmeasured_features))


__all__ = (
    "NEMOTestcaseCard",
    "GYRESurfaceBoundaryCondition",
    "build_gyre_zco_card",
    "build_gyre_zco_lane_certified_card",
    "build_lock_exchange_zco_card",
    "build_overflow_zps_card",
    "apply_orca2_hand_alterations",
    "build_orca2_initial_ts",
    "build_orca2_zps_card",
    "build_orca2g1_flat_card",
    "read_orca2g1_deck",
    "orca2g1_initial_ssh",
    "validate_orca2g1_flat_card",
    "validate_orca2g1_flat_card_for_execution",
    "ORCA2G1_UNMEASURED",
    "build_vortex_zco_card",
    "build_vortex_smt_zps_card",
    "build_tsunami_zco_card",
    "build_swg_card",
    "tsunami_horizontal_coordinates",
    "tsunami_initial_ssh",
    "TSUNAMI_NAMELIST",
    "TSUNAMI_DEVIATIONS",
    "TSUNAMI_UNMEASURED",
    "swg_horizontal_coordinates",
    "swg_surface_wind",
    "swg_wet_mask",
    "SWG_NAMELIST",
    "SWG_MADDISON_NAMELIST",
    "validate_swg_namelist",
    "SWG_DEVIATIONS",
    "SWG_UNMEASURED",
    "vortex_smt_bathymetry",
    "vortex_smt_partial_cell_geometry",
    "validate_vortex_resolution",
    "VORTEX_UNMEASURED",
    "build_nemo_testcase_card",
    "gyre_horizontal_coordinates",
    "gyre_surface_boundary_condition",
    "gyre_vertical_ladder",
    "vortex_horizontal_coordinates",
    "vortex_initial_state_fields",
    "validate_nemo_testcase_card",
    "validate_nemo_testcase_card_for_execution",
    "with_first_wzv_after_ssh",
)


# DECISION 149: parameters a rung-10 trainer must pass as ``exclude``. Since
# round 320 the card runs mode 20, whose coefficient comes from rn_Ud; the
# kappa_Redi scalar only records the nominal aht0 (gradient exactly 0, round 319
# traced-scalar scan). rn_Ud is trained instead, only when a run names it.
ORCA2_RUNG10_FROZEN_PARAMS = {
    "ocean.lat.gm_redi.kappa_Redi": "inert on rung 10 since round 320 (mode 20 reads rn_Ud)",
}
