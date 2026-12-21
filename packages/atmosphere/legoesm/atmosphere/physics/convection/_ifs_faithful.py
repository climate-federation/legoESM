"""BechtoldConfig.use_ifs_ascent: the IFS convection as CUMASTRN runs it.

Wraps the faithful OpenIFS 8f6f722 port (:mod:`._ifs_cumastrn`, oracle-matched
in tests/atmosphere/test_bechtold_ifs_oracle.py) for the legoESM physics
pipeline.  Everything that is NOT the oracle lives here, at the seam:

* inputs: PTENT/PTENQ (total tendency before convection) = the dynamics +
  radiation pair the process-split pipeline has (no vertical diffusion);
  PTENTA/PTENQA = dynamics; PLITOT = 0 (environmental condensate is not
  passed); omega None -> 0; surface heat/moisture fluxes turned into the IFS
  sign (PAHFS = -SHF, PQHFL = -LHF/L_v); one grid length for every column
  (PGAW from ``config.dx_m``); geopotential surface-relative and hydrostatic;
  PQSEN from SATUR (mixed phase); LDSHCV = .TRUE.;
* outputs: convective T/q/u/v tendency = CUMASTRN's increment of
  PTENT/PTENQ/PTENU/PTENV; detrained condensate (liquid + ice, PLUDE) -> the
  cloud-water source; the net precipitation flux divergence (ZDMFUP, whose
  column sum is CUMASTRN's surface rain + snow) -> the surface precipitation;
  the detrained rain and snow (PSNDE) -> the host's rain and snow species, as
  CUDTDQN hands them to the grid-scale cloud scheme.  The host gets back
  exactly the water CUDTDQN removes from the vapour.  The surface snow flux
  PMFLXS(KLEV+1) -> the frozen surface precipitation.

Six run-set constants come from BechtoldConfig (``_TUNABLES``): epsilon_deep
-> ENTRORG (organized entrainment and the test parcel), delta_deep -> DETRPEN,
epsilon_shallow/epsilon_deep -> ENTSHALP (so the shallow rate is
epsilon_shallow), rprcon -> RPRCON, dnoprc -> ZDNOPRC, cape_qadv_weight ->
RCAPQADV; their defaults are sucumf's.  ifs_shallow_nosupply and
ifs_shallow_supply_width_w_m2 select main #2253's no-supply shallow closure
(default "zero", a recorded departure from the source; see the cumastrn
closure).  ifs_hard_switches (default False) selects the smooth (RULE 5) or
OpenIFS-exact elementwise switches.  No other BechtoldConfig field reaches
this path: a non-default value of any of them raises (they configure the
legacy reduction only).
"""
from __future__ import annotations

import math

import jax.numpy as jnp

from legoesm.atmosphere.physics._shared import virtual_temperature
from legoesm.constants import R_d

from ._ifs_cumastrn import IfsTunables, cumastrn
from .._ifs_thermo import lego_thermo, satur_qsat
from ..microphysics.ifs_cloudsc import CloudscConvection

__physics_contract__ = {
    "summary": (
        "Seam between the legoESM pipeline and the faithful CUMASTRN port "
        "(IFS cumulus convection, OpenIFS 8f6f722): input/output mapping only."
    ),
    "inputs": {
        "T": "K", "q_v": "kg kg-1", "p_full": "Pa", "p_half": "Pa",
        "u": "m s-1", "v": "m s-1", "omega": "Pa s-1",
        "shf_w_m2": "W m-2 (positive upward)", "lhf_w_m2": "W m-2 (positive upward)",
        "land_frac": "1", "dT_dt_adv": "K s-1", "dq_dt_adv": "kg kg-1 s-1",
        "dT_dt_other": "K s-1", "dq_dt_other": "kg kg-1 s-1", "dt": "s",
    },
    "outputs": {
        "dT_dt": "K s-1", "dq_v_dt": "kg kg-1 s-1", "dq_c_conv_dt": "kg kg-1 s-1",
        "dq_r_conv_dt": "kg kg-1 s-1", "du_dt_conv": "m s-2", "dv_dt_conv": "m s-2",
        "cape": "J kg-1", "convective_mask": "1 (bool)", "M_u": "kg m-2 s-1",
    },
    "sign_convention": (
        "pipeline surface fluxes positive upward are negated into the IFS "
        "PAHFS/PQHFL sign (negative = upward); mass fluxes positive upward."
    ),
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "OpenIFS 8f6f722 cumastrn.F90 and callees",
    "idealized_test": "tests/atmosphere/test_bechtold_ifs_oracle.py",
}

# BechtoldConfig fields this path reads; every other field must stay default.
_TUNABLES = ("epsilon_deep", "delta_deep", "epsilon_shallow", "rprcon", "dnoprc",
             "cape_qadv_weight")
# Main #2253's no-supply shallow mode and its smoothing width, by name.
_NOSUPPLY_FIELDS = ("ifs_shallow_nosupply", "ifs_shallow_supply_width_w_m2",
                    "ifs_hard_switches", "ifs_openifs_cloud_top_fixer",
                    "ifs_enthalpy_correction")
_READ_FIELDS = ("use_ifs_ascent", "dx_m") + _TUNABLES + _NOSUPPLY_FIELDS


def _hydrostatic_geopotential(T, q_v, p_half):
    """Surface-relative hydrostatic geopotential, surface-last.

    geo_half[:, nlev] = 0; layer increments R_d*Tv*ln(p_lo/p_hi) are summed
    from the surface upward; geo_full is the half-level midpoint.
    """
    geo_half = jnp.zeros_like(p_half)
    Tv = virtual_temperature(T, q_v)
    dphi = R_d * Tv * jnp.log(p_half[:, 1:] / p_half[:, :-1])
    geo_half = geo_half.at[:, :-1].set(jnp.cumsum(dphi[:, ::-1], axis=1)[:, ::-1])
    geo_full = 0.5 * (geo_half[:, :-1] + geo_half[:, 1:])
    return geo_full, geo_half


def _check_config(config):
    # use_ifs_capdcycl must stay default (True) here, so the IFS ascent always
    # gets the driver's lagged surface-flux feed (vote VC39).
    default = type(config)()
    set_ = []
    for f in config._fields:
        if f in _READ_FIELDS:
            continue
        a, b = getattr(config, f), getattr(default, f)
        try:
            same = bool(a == b) if isinstance(a, (bool, int, float, str, tuple, type(None))) else a is b
        except Exception:   # traced leaf: cannot be shown to be the default
            same = False
        if not same:
            set_.append(f)
    if set_:
        raise ValueError(
            "BechtoldConfig.use_ifs_ascent runs the IFS scheme as CUMASTRN does; "
            f"these fields configure only the legacy reduction and must stay default: {set_}")
    if not (isinstance(config.dx_m, (int, float)) and config.dx_m > 0.0):
        raise ValueError("BechtoldConfig.use_ifs_ascent needs the grid length dx_m > 0 "
                         "(cumastrn's ZDX); got %r" % (config.dx_m,))
    # ENTSHALP = epsilon_shallow / epsilon_deep (_tunables): a non-positive
    # epsilon_deep would divide by zero or flip the shallow entrainment sign.
    # A traced value cannot be checked here and passes through.
    if isinstance(config.epsilon_deep, (int, float)) and not config.epsilon_deep > 0.0:
        raise ValueError("BechtoldConfig.use_ifs_ascent needs epsilon_deep > 0 "
                         "(ENTRORG; ENTSHALP = epsilon_shallow/epsilon_deep); got %r"
                         % (config.epsilon_deep,))


def _tunables(config):
    return IfsTunables(
        entrorg=config.epsilon_deep, detrpen=config.delta_deep,
        entshalp=config.epsilon_shallow / config.epsilon_deep, rprcon=config.rprcon,
        zdnoprc=config.dnoprc, rcapqadv=config.cape_qadv_weight,
        shallow_nosupply=config.ifs_shallow_nosupply,
        shallow_supply_width_w_m2=config.ifs_shallow_supply_width_w_m2,
        hard_switches=config.ifs_hard_switches,
        openifs_cloud_top_fixer=config.ifs_openifs_cloud_top_fixer,
        enthalpy_correction=config.ifs_enthalpy_correction)


def ifs_faithful_convection(T, q_v, p_full, p_half, u, v, dt, config, shf_w_m2,
                            lhf_w_m2, land_frac, dT_dt_adv, dq_dt_adv, dT_dt_other,
                            dq_dt_other, omega, out_ctor, *, icon_koe=False,
                            koe_config=None):
    """Run CUMASTRN on the pipeline's columns. Returns (ConvectionOutput, M_u).

    KNOWN DIFFERENCE: KOE blends the IFS plume-type response in 1% bands
    at the final cloud depth and midlevel humidity thresholds. Width zero
    (IconCloudCoverConfig.tiedtke_type_rel_width) restores integer routing.
    Plume activation, transport, and CLOUDSC retain the IFS switches.
    Eligible midlevel launches accumulate over CUASCN. The unused midlevel
    weight goes to the no-convection response.
    The depth and humidity controls in test_bechtold_ifs_oracle.py each
    transfer 0.5 of the hard class weight to the adjacent KOE response at
    the middle of the default band. The peak cloud fraction gaps are 0 and
    0.277751 at default lifetimes. Doubling the deep lifetime exposes a
    0.0857621 gap in the depth control. The convection tendencies are identical.
    """
    _check_config(config)
    if icon_koe and koe_config is None:
        raise ValueError("IFS ICON KOE requires an explicit koe_config")
    if shf_w_m2 is None or lhf_w_m2 is None or land_frac is None:
        raise ValueError("use_ifs_ascent needs shf_w_m2, lhf_w_m2 and land_frac "
                         "(cubasen's surface parcel and cumastrn's land switches)")
    th = lego_thermo()
    # Hybrid-coordinate hosts build pressure, and density-derived surface
    # fluxes, in float64 under x64 whatever the column precision; CUMASTRN's
    # scan carries are typed by the column.
    p_full = jnp.asarray(p_full, T.dtype)
    p_half = jnp.asarray(p_half, T.dtype)
    shf_w_m2 = jnp.asarray(shf_w_m2, T.dtype)
    lhf_w_m2 = jnp.asarray(lhf_w_m2, T.dtype)
    zero = jnp.zeros_like(T)
    z = lambda a: zero if a is None else a
    geo_full, geo_half = _hydrostatic_geopotential(T, q_v, p_half)
    ptent, ptenq = z(dT_dt_other), z(dq_dt_other)
    ncol = T.shape[0]
    pgaw = jnp.full((ncol,), (config.dx_m / (2.0 * th.RA)) ** 2 / math.pi, T.dtype)
    width = 0.
    if icon_koe:
        from legoesm.atmosphere.physics.clouds.icon_cloud_cover import KoeConvection

        width = koe_config.tiedtke_type_rel_width
    o = cumastrn(
        th, dt, pgaw, T, q_v, u, v, zero, z(omega), satur_qsat(th, T, p_full),
        -shf_w_m2, -lhf_w_m2 / th.RLVTT, p_full, p_half, geo_full, geo_half,
        jnp.asarray(land_frac, T.dtype), ptent, ptenq, zero, zero, z(dT_dt_adv),
        z(dq_dt_adv), tun=_tunables(config), koe_type_rel_width=width)
    g_dp = th.RG / (p_half[:, 1:] - p_half[:, :-1])
    koe_convection = None
    if icon_koe:
        ktype = jnp.where(o.ldcum, o.ktype, 0)
        weights = None if o.koe_class_weights is None else o.koe_class_weights.T
        koe_convection = KoeConvection(ktype, weights, o.pmfude_rate, o.plu)
    out = out_ctor(
        dT_dt=o.ptent - ptent,
        dq_v_dt=o.ptenq - ptenq,
        dq_c_conv_dt=g_dp * o.plude,
        cape=o.pcape,
        convective_mask=o.ldcum,
        du_dt_conv=o.ptenu,
        dv_dt_conv=o.ptenv,
        dq_r_conv_dt=g_dp * o.pdmfup,
        precip_frozen_sfc=o.pmflxs[:, -1],
        dq_r_detr_dt=g_dp * o.psnde[:, 0],
        dq_s_detr_dt=g_dp * o.psnde[:, 1],
        icon_koe_convection=koe_convection,
        # raw, as CUMASTRN hands them to CLOUDSC (callpar), for a host that
        # runs CLOUDSC (vote A7'); (ncol, k, nlev) -> (ncol, nlev, k)
        ifs_cloudsc_conv=CloudscConvection(
            plu=o.plu, plude=o.plude,
            pludeli=jnp.moveaxis(o.pludeli, 1, -1),
            psnde=jnp.moveaxis(o.psnde, 1, -1),
            pmfu=o.pmfu, pmfd=o.pmfd, ldcum=o.ldcum, ktype=o.ktype),
    )
    return out, o.pmfu
