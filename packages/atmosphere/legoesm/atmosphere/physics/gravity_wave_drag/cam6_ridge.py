"""CAM6 anisotropic ridge orographic gravity-wave drag (``cam6_ridge``).

A JAX port of the CAM6 (ESCOMP/CAM ``cam_cesm2_1_rel_60``) "beta" ridge scheme
that replaces ``gw_oro`` in CAM6 (``use_gw_oro = .false.``,
``use_gw_rdg_beta = .true.``): ``gw_rdg_calc`` (gw_drag.F90:1936-2203) =
``gw_rdg_src`` + ``gw_rdg_belowpeak`` + ``gw_rdg_break_trap`` (gw_rdg.F90) +
``gw_drag_prof`` with ``kwvrdg`` present and ``satfac_in = 1``
(gw_common.F90), for each of the first ``n_rdg`` ridges of a column, summed.

Algorithm per ridge (k = 0 model top; interface k sits above midpoint k;
``zi`` = interface height above the surface)
----------------------------------------------------------------------
1. ``kwv = 0.001/(hwdth + 0.001)`` (``hwdth`` in km), ``effgw =
   min(effgw_rdg_max, effgw_rdg*hwdth*clngt/gbxar)`` (the area fraction is
   precomputed by ``scripts/data/build_cam6_ridges.py``).
2. Source (``gw_rdg_src``): the source layer is every midpoint below the
   ridge top ``mxdis``; dp-weighted ``rho``, ``u``, ``v``, ``N`` over it.
   The wave vector is across the ridge, ``(xv, yv) = (cos, -sin)(angll)``,
   flipped so the source wind projection is positive; ``U = max(0.01, |.|)``.
   ``m2src = 1 - (kwv*(U + 0.01)/N)^2``; ``Frx = mxdis*N/U/Fr_c``;
   ``Fr2 = Fr_c*(1 + C_GammaMax*anixy*ramp)`` with ``ramp = clip((Frx1 -
   Frx)/(Frx1 - Frx0), 0, 1)`` (dividing-streamline form, DS2017).
   Top of the flow-diversion layer ``tlb = max(mxdis - Fr2*U/N, 0)``, bottom
   of the linear-wave layer ``bwv = max(mxdis - Fr_c*U/N, 0)``.
3. Below the peak (``gw_rdg_belowpeak``): displacements ``hdspwv =
   min(mxdis, Fr_c*U/N)``, ``hdspdw = min(mxdis, Fr2*U/N)``; stresses
   ``tauoro, taudsw = kwv*hdsp^2*rho*N*U``.  On interfaces: ``tauoro`` in
   ``[bwv, mxdis)``, linear to ``taudsw`` in ``[tlb, bwv)``, ``taudsw`` plus
   the low-level form drag ``cd_llb*anixy*kwv*rho*U^2/2*(tlb - zi)`` in
   ``[0, tlb)``; ``min(tauoro, tausat)`` on the source interface.
4. Breaking (``gw_rdg_break_trap``): WKB phase ``sum N/(|ubm| + 0.01)*dz``
   above ``tlb``; where a downslope regime exists (``hdspdw > hdspwv``) the
   interface where it reaches ``3*pi/2`` becomes the source interface
   ``wbr``, ``tauoro`` is capped by the saturation stress there
   (``do_adjust_tauoro``) and the stress is linear from ``taudsw`` at ``tlb``
   to ``tauoro`` at ``wbr``.
5. ``gw_drag_prof`` (shared ``mcfarlane.cam6_c0_drag_prof``): above the
   source interface ``tau(k) = min(tau(k+1), kwv*rhoi*|ubi|^3/ni)`` (no
   Newtonian damping in CAM's ridge branch), critical-level deposition,
   ``tau *= effgw``, limited tendency with the stress below redetermined,
   heating ``-ubm*ubt`` plus gravity-wave diffusion of dse and tracers
   (``prndl = 0.5``).

Smoothing (RULE 5).  Every switch on traced state has a smooth default and
CAM's hard switch at the limit of its field:
``m2_gate_sharpness`` (``m2src > orom2min``: ``sigmoid(s*(m2src -
orom2min))`` multiplying both displacements, ``Fr2*U/N`` in ``tlb``, ``bwv``,
and blending the propagated stress with the held one; ``inf`` = CAM),
``frx_ramp_width`` (C1 clip of the ``Fr2(Frx)`` ramp; 0 = CAM),
``height_clip_sharpness`` (C1 ``max(., 0)`` for ``tlb``/``bwv`` [1/m];
``inf`` = CAM), ``softmin_sharpness`` (p-norm smooth min for the two
displacement caps, both ``min(tauoro, tausat)``, the profile's
``min(tau(k+1), tausat)`` and the tendency limiters; 1e12 = CAM),
``crit_level_sharpness`` / ``crit_level_floor`` (as ``mcfarlane``), and
``umcfac_abs_width`` / ``umcfac_sign_width`` / ``taumin_ramp_width`` (the
umcfac ``|0 - ubm|`` and sign, and the taumin zeroing of the shared drag
profile; McFarlane's values, 0 = CAM; votes A/A/A 2026-12-04).
Hard, as voted (level-index searches; codex/GLM/author a/a/a): the source,
zone and breaking-level searches, and the predicate ``hdspdw > hdspwv`` of
the breaking-level search, which is evaluated on the EXACT-min displacements
so the regime is CAM's.  Hard numerical guards kept from CAM: the 0.01 m/s
wind floors, ``sign`` of the source projection, ``ni > orostratmin`` (cannot
bind: ``gw_prof`` floors ``ni`` at ``sqrt(5e-5)`` > 0.002).
KNOWN DIFFERENCE at the defaults vs the CAM oracle: pinned per column in
``tests/atmosphere/hydrostatic/unit/test_gw_rdg_cam6_oracle.py``.

CAM branches NOT ported (never selected by the CAM6 f09 namelist; no switch):
``do_divstream = .false.`` (Scinocca-McFarlane), ``do_smooth_regimes``,
``do_backward_compat``, trapped lee waves (``trpd_leewv_rdg_beta``), the
isotropic-obstacle kluge (``isoflag = 0``), the gamma ridges, and the
``C_BetaMax_DS`` downslope amplification (multiplied by 0 in CAM6).
``tau_0_ubc = .false.`` and no ``vramp`` (``gw_top_taper = .false.``), as in
CAM6 L32.

Energy (RULE 0).  A layer loses kinetic energy at the step-mean rate
``-(u*du + dt/2*|du|^2)`` [W/kg] (``du`` the tendency); all of it comes back
as heat in that layer and the dse/tracer diffusion is zero-flux, so column
energy is unchanged to round-off.  KNOWN DIFFERENCE from CAM, no switch (votes author/codex A/A, GLM
rate limited, 2026-12-25): CAM heats by ``-u*du`` only and hands the rest,
``sum dp/g*dt/2*|du|^2`` (``energy_change``), to its energy checker as
``flx_heat``, a SOURCE of energy.  Its size: 0.009-0.015 W/m^2 in the global
mean of six model states (July and January, 1800 s step), up to 49 W/m^2 in
one cell, 14-54 W/m^2 in the three strongest-drag oracle columns (8-10).  The
oracle test compares after adding that term back.  ``mcfarlane`` still heats
as CAM does.  Momentum goes to the solid Earth through the
bottom-interface stress and leaves through the model top where ``tau(top)
!= 0``.  Each layer's tendency opposes the LOCAL projected wind (CAM
``sign(ubtl, -ubm)``), so where that projection reverses with height the
column's signed momentum change is not ``(xv, yv)*(tau_bottom - tau_top)``;
the per-level relation in ``__physics_contract__`` is the one that holds.

References
----------
- Scinocca, J. F. and McFarlane, N. A. (2000). QJRMS, 126, 2353-2393.
- ESCOMP/CAM cam_cesm2_1_rel_60 (a03b84b7): gw_rdg.F90, gw_drag.F90
  (gw_rdg_calc), gw_common.F90 (gw_drag_prof, energy_change).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.gravity_wave_drag.config import CAM6RidgeConfig
from legoesm.atmosphere.physics.gravity_wave_drag.e3sm_cam import gw_prof
from legoesm.atmosphere.physics.gravity_wave_drag.mcfarlane import (
    cam6_c0_drag_prof,
)
from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput
from legoesm.core.smooth import (
    max_c1,
    pnorm_smooth_min,
    sigmoid_switch,
    smooth_max_c1,
    smooth_min_c1,
    validate_smoothing_width,
)

__physics_contract__ = {
    "summary": (
        "CAM6 anisotropic ridge orographic gravity-wave drag (gw_rdg beta): "
        "per-ridge dividing-streamline source with flow-diversion form drag, "
        "downslope-wind and linear-wave stresses, WKB breaking level, "
        "saturation profile with critical-level deposition, limited momentum "
        "tendency, frictional heating and gravity-wave eddy diffusion of dse "
        "and tracers (ESCOMP/CAM cam_cesm2_1_rel_60)."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "K", "p_half": "Pa",
        "z_full": "m (above the surface)", "z_half": "m (above the surface)",
        "rho": "kg/m^3", "dt": "s",
        "ridges": "(ncol, nrdg, 5): mxdis [m], angll [deg from north], "
                  "anixy [1], hwdth [km], area fraction hwdth*clngt/gbxar [1]",
        "tracers": "kg/kg or 1/kg (optional dict of per-mass mixing ratios)",
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "K/s", "eps_gwd": "W/m^2",
        "dq_dt": "tracer units / s",
    },
    "sign_convention": (
        "z up; phase speed c = 0.  Each ridge's stress tau >= 0 on interfaces "
        "is carried along its cross-ridge unit vector (xv, yv), oriented so "
        "the source-layer wind projection is positive; the acceleration ubt = "
        "g*dtau/dp is signed against the local projected wind ubm, so "
        "ubm*ubt <= 0 at every level.  Heating dT_dt = (-ubm*ubt + dttdf)/c_pd "
        "summed over ridges, less dt/2*(du_dt^2 + dv_dt^2)/c_pd; dttdf is a "
        "zero-flux diffusion of dse."
    ),
    # The KE removed over dt is returned as heat in full.  Momentum is a sink
    # to the mountain and leaks through the model top, as in CAM.
    "conserves": ["energy"],
    "differentiable": True,
    "reference": (
        "ESCOMP/CAM cam_cesm2_1_rel_60 gw_rdg.F90 / gw_drag.F90 gw_rdg_calc / "
        "gw_common.F90; Scinocca & McFarlane (2000), QJRMS 126, 2353-2393"
    ),
    "idealized_test": (
        "tests/atmosphere/hydrostatic/unit/test_gw_rdg_cam6_oracle.py: CAM "
        "Fortran oracle columns at the hard limit; per-column gaps at the "
        "defaults; gradient through the switches; per-level momentum budget "
        "du*dp/g = xv*sign(-ubm)*(tau[k+1] - tau[k])"
    ),
}

# --- CAM6 fixed parameters (ESCOMP/CAM cam_cesm2_1_rel_60) ---
_N2MIN = 5.0e-5              # gw_common.F90 gw_prof n2min [1/s^2]
_KWV_SCALE = 0.001           # gw_drag.F90:2077 kwvrdg = 0.001/(hwdth + 0.001)
_WIND_FLOOR = 0.01           # gw_rdg.F90:368,382,884 wind floors [m/s]
_SATFAC = 1.0                # gw_drag.F90:2130 satfac_in
_WKB_BREAK_PHASE = 1.5 * math.pi   # gw_rdg.F90:927 breaking phase [rad]
_SECONDS_PER_DAY = 86400.0


def _take(a: jax.Array, idx: jax.Array) -> jax.Array:
    return jnp.take_along_axis(a, idx[:, None], axis=1)[:, 0]


def _ridge_stress(mxdis, angll, anixy, kwv, cfg, u, v, T, pmid, pint, dp, zi,
                  rhoi, nm, ni):
    """One ridge's interface stress before propagation (gw_rdg_src +
    gw_rdg_belowpeak + gw_rdg_break_trap).  Returns ``(tau, src_level, ubm,
    ubi, xv, yv, g_m2)``; ``src_level`` is CAM's 1-based value."""
    ncol, nlev = u.shape
    p = cfg.softmin_sharpness
    # ---- gw_rdg_src: source layer = midpoints below the ridge top ----
    src = jnp.sum(zi > mxdis[:, None], axis=1).astype(jnp.int32)
    w = jnp.where(jnp.arange(nlev)[None, :] >= (src - 1)[:, None], dp, 0.0)
    dpsrc = pint[:, -1] - _take(pint, src - 1)
    rsrc = jnp.sum(w * pmid / (constants.R_d * T), axis=1) / dpsrc
    usrc = jnp.sum(w * u, axis=1) / dpsrc
    vsrc = jnp.sum(w * v, axis=1) / dpsrc
    nsrc = jnp.sum(w * nm, axis=1) / dpsrc
    # The file's angle is a missing value where there is no ridge.
    ragl = jnp.where(mxdis <= cfg.orohmin_m, 0.0, jnp.deg2rad(angll))
    xv, yv = jnp.cos(ragl), -jnp.sin(ragl)
    ubmsrc = usrc * xv + vsrc * yv
    sgn = jnp.where(ubmsrc >= 0.0, 1.0, -1.0)
    xv, yv = sgn * xv, sgn * yv
    ubm = u * xv[:, None] + v * yv[:, None]
    ubmsrc = jnp.maximum(_WIND_FLOOR, jnp.abs(ubmsrc))
    nu2 = (nsrc / (ubmsrc + _WIND_FLOOR)) ** 2
    m2src = (nu2 - kwv ** 2) / nu2
    if cfg.m2_gate_sharpness == math.inf:
        # CAM's strict test (sigmoid_switch's hard form is >=)
        g_m2 = (m2src > cfg.orom2min).astype(u.dtype)
    else:
        g_m2 = sigmoid_switch(m2src - cfg.orom2min, cfg.m2_gate_sharpness)

    fr1 = cfg.fr_c
    frx = mxdis * nsrc / ubmsrc / cfg.fr_c
    ramp_raw = (cfg.frx1 - frx) / (cfg.frx1 - cfg.frx0)
    ramp = smooth_min_c1(
        smooth_max_c1(ramp_raw, jnp.zeros_like(ramp_raw), cfg.frx_ramp_width),
        jnp.ones_like(ramp_raw), cfg.frx_ramp_width)
    fr2 = fr1 + fr1 * cfg.c_gammamax * anixy * ramp
    un = ubmsrc / nsrc
    tlb = max_c1(mxdis - g_m2 * fr2 * un, jnp.zeros_like(un),
                 cfg.height_clip_sharpness)
    bwv = g_m2 * max_c1(mxdis - fr1 * un, jnp.zeros_like(un),
                        cfg.height_clip_sharpness)

    # ---- gw_rdg_belowpeak ----
    hdspwv = g_m2 * pnorm_smooth_min(mxdis, fr1 * un, p, 0.0)
    hdspdw = g_m2 * pnorm_smooth_min(mxdis, fr2 * un, p, 0.0)
    amp = kwv * rsrc * nsrc * ubmsrc
    tauoro = amp * hdspwv ** 2
    taudsw = amp * hdspdw ** 2
    form = cfg.cd_llb * anixy * kwv * rsrc * 0.5 * ubmsrc ** 2
    mx, bw, tl = mxdis[:, None], bwv[:, None], tlb[:, None]
    to, td = tauoro[:, None], taudsw[:, None]
    in2 = (zi < bw) & (zi >= tl)
    tau = jnp.where((zi < mx) & (zi >= bw), to, 0.0)
    tau = jnp.where(
        in2, to + (td - to) * (bw - zi) / jnp.where(in2, bw - tl, 1.0), tau)
    tau = jnp.where((zi < tl) & (zi >= 0.0),
                    td + form[:, None] * (tl - zi), tau)
    iface = jnp.arange(nlev + 1)[None, :]
    ni_s = _take(ni, src - 1)
    tausat = jnp.where(
        ni_s > cfg.orostratmin,
        cfg.fr_c ** 2 * kwv * _take(rhoi, src - 1) * ubmsrc ** 3 / ni_s, 0.0)
    tau = jnp.where(iface == (src - 1)[:, None],
                    pnorm_smooth_min(tauoro, tausat, p, 0.0)[:, None], tau)

    # ---- gw_rdg_break_trap (no trapped lee waves) ----
    ubi = jnp.concatenate(
        [ubm[:, :1], 0.5 * (ubm[:, :-1] + ubm[:, 1:]), ubm[:, -1:]], axis=1)
    mwkb = nm / (jnp.abs(ubm) + _WIND_FLOOR)
    ztop = zi[:, :-1]
    delz = jnp.where(ztop > tl, jnp.minimum(ztop - zi[:, 1:], ztop - tl), 0.0)
    phs = jnp.cumsum((mwkb * delz)[:, ::-1], axis=1)[:, ::-1]   # interfaces 0..nlev-1
    nbr = jnp.sum(phs >= _WKB_BREAK_PHASE, axis=1).astype(jnp.int32)
    # Predicate of the breaking-level search, on CAM's exact-min displacements.
    fr2_hard = fr1 + fr1 * cfg.c_gammamax * anixy * jnp.clip(ramp_raw, 0.0, 1.0)
    downslope = ((m2src > cfg.orom2min)
                 & (jnp.minimum(mxdis, fr2_hard * un) > jnp.minimum(mxdis, fr1 * un)))
    breaks = downslope & (nbr > 0)
    src = jnp.where(breaks, nbr, src)
    wbr = jnp.where(breaks, _take(zi, src - 1), 0.0)
    tausat = (cfg.fr_c ** 2 * kwv * _take(rhoi, src - 1)
              * jnp.abs(_take(ubi, src - 1)) ** 3 / _take(ni, src - 1))
    tauoro = jnp.where(breaks, pnorm_smooth_min(tauoro, tausat, p, 0.0), tauoro)
    wb, to = wbr[:, None], tauoro[:, None]
    inb = (zi < wb) & (zi >= tl)
    tau = jnp.where(
        inb, to + (td - to) * (wb - zi) / jnp.where(inb, wb - tl, 1.0), tau)
    # Nothing from an obstacle below orohmin (static ridge data).
    tau = jnp.where((mxdis >= cfg.orohmin_m)[:, None], tau, 0.0)
    return tau, src, ubm, ubi, xv, yv, g_m2


def cam6_ridge_gwd(
    u: jax.Array,
    v: jax.Array,
    T: jax.Array,
    p_full: jax.Array,
    p_half: jax.Array,
    z_full: jax.Array,
    z_half: jax.Array,
    rho: jax.Array,
    lat: jax.Array,
    dt: float,
    config: CAM6RidgeConfig,
    *,
    ridges: jax.Array | None = None,
    tracers: dict | None = None,
    return_diagnostics: bool = False,
) -> GWDOutput | tuple[GWDOutput, dict]:
    """CAM6 ridge orographic gravity-wave drag tendencies.

    Standard GWD backend signature; column arrays (ncol, nlev), k = 0 top.
    ``z_full`` / ``z_half`` are heights above the surface (CAM ``zm`` /
    ``zi``); ``p_full`` and ``lat`` are unused (CAM's midpoint is the
    interface mean).  ``ridges`` (ncol, nrdg >= config.n_rdg, 5) is REQUIRED
    (see ``__physics_contract__``; built by
    ``scripts/data/build_cam6_ridges.py``).  ``tracers`` are diffused by the
    gravity-wave eddy diffusion (tendencies in ``GWDOutput.dq_dt``).
    ``return_diagnostics=True`` also returns ``{"tau_x", "tau_y"}`` (ncol,
    nlev+1) [Pa], the ridge-summed stress vector on interfaces after the
    tendency limiters (CAM ``TAUARDGBETAX/Y``; ``[:, -1]`` is the surface
    stress ``TAUGWX/Y``), and ``"flx_heat"`` (ncol,) [W/m^2], the column's
    total-energy change (CAM ``energy_change``; zero to round-off here).
    """
    if ridges is None:
        raise ValueError(
            "cam6_ridge needs per-column ridge data (ridges): set "
            "oro_ridge_path to the file built by "
            "scripts/data/build_cam6_ridges.py.  Only the MPAS/Voronoi lane "
            "wires ridge data.")
    if ridges.ndim != 3 or ridges.shape[2] != 5 or ridges.shape[1] < config.n_rdg:
        raise ValueError(
            f"cam6_ridge: ridges has shape {ridges.shape}; expected "
            f"(ncol, >= n_rdg = {config.n_rdg}, 5).")
    # a traced fr_c (calibration) is bounded by its transform, not checked here
    if isinstance(config.fr_c, (int, float)) and not config.fr_c <= 1.0:
        raise ValueError(f"cam6_ridge: fr_c must be <= 1 (CAM gw_rdg_readnl), got {config.fr_c!r}")
    for _w in ("umcfac_abs_width", "umcfac_sign_width", "taumin_ramp_width"):
        validate_smoothing_width(_w, getattr(config, _w))
    ncol, nlev = u.shape
    g, c_pd = constants.g, constants.c_pd
    pint = p_half
    pmid = 0.5 * (pint[:, :-1] + pint[:, 1:])
    dp = pint[:, 1:] - pint[:, :-1]
    piln = jnp.log(pint)
    rhoi, _ti, nm, ni = gw_prof(T, pmid, pint, c_pd, constants.R_d, g, _N2MIN)
    dse = c_pd * T + g * z_full
    zi = z_half

    def one_ridge(r):
        mxdis, angll, anixy, hwdth, afrac = (r[:, i].astype(u.dtype) for i in range(5))
        kwv = _KWV_SCALE / (hwdth + _KWV_SCALE)
        effgw = jnp.minimum(config.effgw_rdg_max, config.effgw_rdg * afrac)
        tau0, src, ubm, ubi, xv, yv, g_m2 = _ridge_stress(
            mxdis, angll, anixy, kwv, config, u, v, T, pmid, pint, dp, zi,
            rhoi, nm, ni)
        ubt, tau, tau_lim, dttdf, dq = cam6_c0_drag_prof(
            tau0, src, effgw, ubm, ubi, T, rhoi, nm, ni, piln, pmid, dp, dse,
            tracers, dt, sat_num=kwv, sat_den=_SATFAC, damp=None,
            softmin_sharpness=config.softmin_sharpness,
            crit_level_sharpness=config.crit_level_sharpness,
            crit_level_floor=config.crit_level_floor, umcfac=config.umcfac,
            tndmax=config.tndmax_per_day / _SECONDS_PER_DAY,
            prndl=config.prndl, prop_weight=g_m2,
            taumin_ramp_width=config.taumin_ramp_width,
            umcfac_abs_width=config.umcfac_abs_width,
            umcfac_sign_width=config.umcfac_sign_width)
        tau_out = jnp.concatenate([tau[:, :1], tau_lim.T], axis=1)
        return (ubt * xv[:, None], ubt * yv[:, None], -ubm * ubt + dttdf, dq,
                tau_out * xv[:, None], tau_out * yv[:, None])

    per = jax.vmap(one_ridge)(jnp.moveaxis(ridges[:, :config.n_rdg, :], 1, 0))
    du_dt, dv_dt, ds_dt, dq_dt, tau_x, tau_y = jax.tree_util.tree_map(
        lambda a: jnp.sum(a, axis=0), per)
    # CAM's -u*du leaves out dt/2*|du|^2 of the kinetic energy change (RULE 0)
    ds_dt = ds_dt - 0.5 * dt * (du_dt ** 2 + dv_dt ** 2)
    dT_dt = ds_dt / c_pd
    # Column KE dissipation diagnostic (same definition as mcfarlane).
    dz = jnp.clip(jnp.abs(z_half[:, :-1] - z_half[:, 1:]), 1.0, None)
    eps_gwd = -jnp.sum(rho * (u * du_dt + v * dv_dt) * dz, axis=1)
    out = GWDOutput(du_dt=du_dt, dv_dt=dv_dt, dT_dt=dT_dt, eps_gwd=eps_gwd,
                    dq_dt=dq_dt)
    if not return_diagnostics:
        return out
    # CAM energy_change (gw_common.F90): column total-energy change.
    flx_heat = jnp.sum(dp / g * (ds_dt + du_dt * (u + du_dt * 0.5 * dt)
                                 + dv_dt * (v + dv_dt * 0.5 * dt)), axis=1)
    return out, {"tau_x": tau_x, "tau_y": tau_y, "flx_heat": flx_heat}
