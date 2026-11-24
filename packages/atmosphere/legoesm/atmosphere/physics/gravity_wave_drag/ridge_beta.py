"""CAM6 anisotropic beta-ridge orographic gravity-wave drag (CAM ``gw_rdg``).

A JAX port of the CAM6 (ESCOMP/CAM ``cam_cesm2_1_rel_60``, a03b84b7) ridge
branch of ``gw_tend`` (gw_drag.F90:1841-1872, ``use_gw_rdg_beta = .true.``,
the cam6-physics default orographic drag that replaces ``gw_oro``):
``gw_prof`` + ``gw_rdg_calc`` (gw_drag.F90:1936-2203), i.e. for each of the
first ``n_rdg_beta = 10`` ridges of a column ``gw_rdg_src``,
``gw_rdg_belowpeak`` and ``gw_rdg_break_trap`` (gw_rdg.F90) followed by
``gw_drag_prof`` with the ridge wavenumber ``kwvrdg``, ``satfac = 1`` and the
gravity-wave eddy diffusion on, the tendencies summed over ridges (every
ridge sees the same input state).  Ridge parameters come from CAM's
topography file (MXDIS, ANGLL, ANIXY, HWDTH, CLNGT, GBXAR), copied onto the
model cells by ``legoesm.grids.topography.load_ridge_beta``.

Oracle: ``scripts/validate/oracle/gw_rdg_cam6`` compiles the CAM Fortran
unmodified; ``tests/atmosphere/hydrostatic/unit/test_gw_rdg_cam6_oracle.py``
matches it at the hard limit (every width 0, ``softmin_sharpness = inf``).

CAM6 options ported (build-namelist cam6): ``gw_rdg_do_divstream = .true.``,
``do_smooth_regimes = .false.``, ``do_adjust_tauoro = .true.``,
``do_backward_compat = .false.``, ``trpd_leewv_rdg_beta = .false.``,
``gw_rdg_do_vdiff = .true.``, ``C_BetaMax_DS = 0`` (its divided-streamline
amplification ``dswamp`` multiplies by 0 and is not ported).  NOT ported
(unreachable at those settings): the non-divstream ``taulin``/``C_BetaMax_SM``
branch, smooth regimes, backward-compat profile, trapped lee waves, the
isotropic ``isoflag`` direction (``gw_rdg_calc`` always passes 0, so
``orovmin`` is unused), ``tlb_level``/``bwv_level`` (read only by trapped
waves) and the ``orostratmin`` saturation at the source interface in
``gw_rdg_belowpeak`` (always overwritten: by ``gw_drag_prof`` at the kept
source level, by the breaking profile when the source moves up, or left at
``min(0, .) = 0`` in the blocked regime).

Algorithm (k = 0 model top; interface k sits above midpoint k; zi = height
above the surface, zi[nlev] = 0), per ridge:

1. ``kwv = 1e-3/(hwdth + 1e-3)`` [1/m] (hwdth in km), ``effgw =
   min(effgw_max, effgw_rdg*hwdth*clngt/gbxar)``.
2. Source: every layer whose bottom interface lies at or below the ridge
   height ``mxdis``; dp-weighted ``rho = pmid/(R_d T)``, ``u``, ``v``, ``nm``
   normalised by the pressure interval.  Ridge-normal direction
   ``(cos a, -sin a)`` from ANGLL ``a`` (0 where ``mxdis <= orohmin``),
   flipped to point downwind; ``U = max(0.01, |u_src.n|)``.
3. Regime: ``m2src = 1 - kwv^2 (U+0.01)^2/N^2 > orom2min`` launches waves,
   otherwise the flow is blocked.  ``Frx = mxdis N/U/Fr_c``; the divided
   streamline factor ``Fr2 = Fr_c (1 + C_GammaMax anixy R)``, R the clip of
   ``(Frx1 - Frx)/(Frx1 - Frx0)`` to [0, 1].
4. Below the peak (``gw_rdg_belowpeak``): ``hdspwv = min(mxdis, Fr_c U/N)``,
   ``hdspdw = min(mxdis, Fr2 U/N)``, ``tauoro``/``taudsw = kwv h^2 rho N U``,
   stress ``tauoro`` from ``bwv = mxdis - hdspwv`` up to ``mxdis``, linear
   to ``taudsw`` at ``tlb = mxdis - hdspdw``, plus the blocking drag
   ``cd_llb anixy kwv rho U^2/2 (tlb - z)`` below ``tlb``.  Blocked flow:
   only the blocking drag below ``mxdis`` (``tlb = mxdis``).
5. Breaking (``gw_rdg_break_trap``): WKB phase ``int_tlb^z N/(|ubm|+0.01)``;
   if it reaches 3pi/2 (and ``hdspdw > hdspwv``) the lowest interface where
   it does is ``wbr``, the new source level; ``tauoro`` is capped by the
   saturation stress there and the stress is linear from ``taudsw`` at
   ``tlb`` to ``tauoro`` at ``wbr``.
6. ``gw_drag_prof`` (``kwvrdg``): above the source ``tau = min(tau_below,
   tausat)``, ``tausat = kwv rhoi |ubi|^3/ni`` zeroed at a critical level
   (``ubi`` changes sign across the layer), no Newtonian damping; both zeroed
   below ``taumin = 1e-10 Pa``; ``tau *= effgw``; top-down tendency ``g
   dtau/dp`` limited to ``0.5 |ubm|/dt`` and to ``tndmax = 400 m/s/day``,
   the stress below a limited layer redetermined; frictional heating
   ``-ubm*ubt`` plus the implicit eddy diffusion (``prndl = 0.5``) of
   ``dse`` and every tracer.

Smoothing (RULE 5).  Every branch on traced state is a smooth function whose
width is a ``RidgeBetaConfig`` field; 0 (``softmin_sharpness = inf``) is
CAM's hard switch exactly.  Steps are one-sided C1 ramps
(``legoesm.core.smooth.step_rel``, exactly 0 where CAM's test is false, ramp
over ``width`` on the true side), positive parts ``positive_part_rel``, min
of stresses the p-norm smooth min, sign/abs ``tanh`` forms:

* ``height_width_m`` [m]: source-layer inclusion and source level
  (``zi`` vs ``mxdis``), the below-peak profile pieces and positive parts
  (``bwv``, ``tlb``, ``min(mxdis, .)``), the WKB phase above ``tlb``, the
  breaking region ``[tlb, wbr)`` and the ``hdspdw > hdspwv`` gate;
* ``wind_width_ms`` [m/s]: the downwind flip ``sign(u_src.n)``, ``|.|``,
  the ``max(0.01, .)`` floor, ``|ubm|`` of the phase and the limiter, the
  critical-level sign tests and the sign of the tendency;
* ``m2_width`` [1]: the wave/blocked regime ``m2src > orom2min``;
* ``froude_width`` [1]: the clip of the divided-streamline ramp;
* ``phase_width_rad`` [rad]: the ``phase >= 3pi/2`` breaking test (the
  breaking interface becomes a soft one-hot, ``wbr`` its weighted height);
* ``softmin_sharpness`` [1]: ``min(tauoro, tausat)``, ``min(tau_below,
  tausat)`` and the two tendency limiters;
* ``taumin_ramp_width_pa`` [Pa]: the ``taumin`` zeroing.

Static selections are exact (RULE 5 out of scope): ``mxdis`` floored at 0,
``mxdis < orohmin`` (no drag) and ``mxdis <= orohmin`` (angle 0), the
efficiency ``min``.  ``n2min`` (gw_prof) is hard, as in ``mcfarlane.py``.

KNOWN DIFFERENCES (vs the CAM6 oracle, 14 L32 columns; per column and per
width in ``tests/atmosphere/oracle_fixtures/gw_rdg_cam6_default_gaps.json``,
measured 2026-11-24 by ``scripts/validate/oracle/gw_rdg_cam6/measure_gaps.py``):

* production widths (the defaults): per-column max-norm relative error of
  du/dt <= 2.8e-3 and dv/dt <= 2.1e-2 on the natural columns; 0.10 and 0.32
  on the two columns whose synthetic switch ridges sit inside the phase and
  m2 bands (fixture construction, ``make_fixture.SWITCH_CASES``), max
  absolute 9.1e-4 m/s^2 there.  Each width alone moves its own switch
  column only; ``softmin_sharpness`` (p = 50) moves 10 columns by <= 1.6e-6
  m/s^2.  Recovering CAM: every width 0 and ``softmin_sharpness = inf``.
* hard limit: field max-norm <= 1e-10 for every output; per column the
  momentum is within 1.1e-9 (column 6): above a limited layer CAM's
  constant-stress recursion keeps the magnitude of a negative one-ulp
  ``ubtl`` and doubles it per layer; the port reproduces the recursion but
  its seed ulp depends on XLA's fusion.
* invariants: ``u du + v dv <= 0`` per ridge, column KE returned as heat and
  zero-flux diffusion hold at every width (tests); a soft one-hot breaking
  level (``phase_width_rad > 0``) blends the linear breaking profile of two
  interfaces where CAM has one.
* model difference (not an oracle gap): the ridge parameters are CAM's
  1.9x2.5 FV topography product copied from the nearest FV box onto each
  MPAS cell (``load_ridge_beta``), keeping that box's GBXAR, so a cell's
  efficiency ``hwdth*clngt/gbxar`` is the box's, not re-derived for the cell.

References
----------
- Bacmeister, J. T., et al. (CAM6 anisotropic orographic drag, CESM2);
  ESCOMP/CAM cam_cesm2_1_rel_60 gw_rdg.F90, gw_drag.F90 (gw_rdg_calc),
  gw_common.F90 (gw_prof, gw_drag_prof), gw_diffusion.F90.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.gravity_wave_drag.config import RidgeBetaConfig
from legoesm.atmosphere.physics.gravity_wave_drag.e3sm_cam import (
    gw_diff_tend,
    gw_diff_tridiag_coeffs,
    gw_ediff,
    gw_prof,
)
from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput
from legoesm.core.smooth import (
    abs_tanh,
    pnorm_smooth_min,
    positive_part_rel,
    sign_tanh,
    step_rel,
    validate_smoothing_width,
    zero_at_or_below,
)

# Machine-checked scheme contract (see tests/test_physics_contracts.py).
__physics_contract__ = {
    "summary": (
        "CAM6 anisotropic beta-ridge orographic gravity-wave drag (gw_rdg, "
        "use_gw_rdg_beta): per-ridge source below the ridge top, divided-"
        "streamline and blocked regimes, low-level blocking drag, WKB wave "
        "breaking, saturation/critical-level stress profile with ridge "
        "wavenumber, limited momentum tendency, frictional heating and "
        "gravity-wave eddy diffusion of dse and tracers, summed over ridges "
        "(ESCOMP/CAM cam_cesm2_1_rel_60)."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "K",
        "p_full": "Pa", "p_half": "Pa", "z_full": "m", "z_half": "m",
        "rho": "kg/m^3", "lat": "rad", "dt": "s",
        "ridge": ("(ncol, 6, nrdg): MXDIS [m], ANGLL [deg], ANIXY [1], "
                  "HWDTH [km], CLNGT [km], GBXAR [km^2]"),
        "tracers": "kg/kg or 1/kg (optional dict of per-mass mixing ratios)",
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "K/s", "eps_gwd": "W/m^2",
        "dq_dt": "tracer units / s",
    },
    "sign_convention": (
        "z up, zi height above the surface; interface k above midpoint k "
        "(k=0 top).  Stress tau >= 0 on interfaces is carried along the "
        "ridge-normal unit vector flipped downwind (xv, yv); the deposited "
        "acceleration g*dtau/dp is signed against the projected wind ubm, so "
        "u*du_dt + v*dv_dt = ubm*ubt <= 0 per ridge; the layer's momentum "
        "change dp/g*du = sign(-ubm)*(tau(k+1) - tau(k))*xv (stress "
        "divergence), the surface-interface stress is taken from the solid "
        "earth.  dT_dt = (-ubm*ubt + dttdf)/c_pd: local KE return plus a "
        "zero-flux diffusion of dse whose column integral vanishes."
    ),
    # c = 0 waves carry no wave-energy flux; the removed KE is returned as
    # heat per ridge, the eddy diffusion conserves column dse and tracer mass.
    # Momentum is a sink to the solid earth and leaks through the model top
    # where tau(top) != 0, as in CAM.
    "conserves": ["energy"],
    "differentiable": True,
    "reference": (
        "Bacmeister et al. CAM6 ridge scheme; ESCOMP/CAM cam_cesm2_1_rel_60 "
        "gw_rdg.F90 / gw_drag.F90 (gw_rdg_calc) / gw_common.F90 / "
        "gw_diffusion.F90"
    ),
    "idealized_test": (
        "tests/atmosphere/hydrostatic/unit/test_gw_rdg_cam6_oracle.py: CAM "
        "Fortran oracle columns at the hard limit, per-column default gaps, "
        "check_grads per width; layer momentum = stress divergence; ridge "
        "below orohmin -> zero tendency; u*du_dt + v*dv_dt <= 0"
    ),
}

# --- CAM6 fixed parameters (ESCOMP/CAM cam_cesm2_1_rel_60) ---
N_RDG_BETA = 10               # build-namelist cam6 n_rdg_beta (ridges used per column)
_N2MIN = 5.0e-5               # gw_common.F90 gw_prof n2min [1/s^2]
_TAUMIN_PA = 1.0e-10          # gw_common.F90 taumin [Pa]
_UMCFAC = 0.5                 # gw_common.F90 umcfac [1]
_TNDMAX = 400.0 / 86400.0     # gw_common.F90 tndmax [m/s^2]
_KWV_HWDTH_KM = 1.0e-3        # gw_drag.F90 gw_rdg_calc: kwvrdg = 0.001/(hwdth + 0.001)
_UBMSRC_MIN = 0.01            # gw_rdg.F90 gw_rdg_src: ubmsrc = max(0.01, ubmsrc) [m/s]
_U_OFFSET = 0.01              # gw_rdg.F90 (nsrc/(ubmsrc+.01)), m2 = (nm/(|ubm|+.01))^2 [m/s]
_PHASE_BREAK = 1.5 * math.pi  # gw_rdg.F90 gw_rdg_break_trap: phswkb >= 1.5*pii
_HALF_TURN_DEG = 180.0       # gw_rdg_src: ragl = angxy * pii/180 (CAM's operation order)
_LLB_HALF = 0.5               # gw_rdg.F90 belowpeak: Coeff_LB*kwv*rsrc*0.5*U^2*(tlb-z)


def _gt(x, w):
    """Weight of CAM's ``x > 0``: hard at ``w == 0``, else the one-sided C1
    ramp ``step_rel`` (exactly 0 for ``x <= 0``, exactly 1 for ``x >= w``)."""
    if w == 0:
        return (x > 0).astype(x.dtype)
    return step_rel(x, 1.0, w)


def _ge(x, w):
    """Weight of CAM's ``x >= 0``; smooth form as :func:`_gt` (the tie
    ``x == 0`` differs only at the hard limit)."""
    if w == 0:
        return (x >= 0).astype(x.dtype)
    return step_rel(x, 1.0, w)


def _pos(x, w):
    """CAM's ``max(x, 0)``; ``positive_part_rel`` with band ``w`` [units of x]."""
    return positive_part_rel(x, 1.0, w)


def _floor(a, floor, w):
    """CAM's ``max(floor, a)``; smooth: ``floor + positive_part(a - floor)``."""
    if w == 0:
        return jnp.maximum(floor, a)
    return floor + _pos(a - floor, w)


def _cap(a, b, w):
    """CAM's ``min(a, b)``; smooth: ``a - positive_part(a - b)``."""
    if w == 0:
        return jnp.minimum(a, b)
    return a - _pos(a - b, w)


def _clip01(x, w):
    """CAM's clip of ``x`` to [0, 1]; smooth: difference of positive parts."""
    if w == 0:
        return jnp.clip(x, 0.0, 1.0)
    return _pos(x, w) - _pos(x - 1.0, w)


def _min_stress(a, b, p, eps):
    """``min(a, b)`` of non-negative stresses: exact at ``p = inf``, else the
    p-norm smooth min (the mcfarlane/e3sm_cam form)."""
    if p == math.inf:
        return jnp.minimum(a, b)
    return pnorm_smooth_min(a, b, p, eps)


def validate_ridge_beta_config(cfg: RidgeBetaConfig) -> None:
    """Refuse widths outside the one legal RULE 5 range and a non-positive
    ``softmin_sharpness`` (static checks, before tracing)."""
    for name in ("height_width_m", "wind_width_ms", "m2_width",
                 "froude_width", "phase_width_rad", "taumin_ramp_width_pa"):
        validate_smoothing_width(f"RidgeBetaConfig.{name}", getattr(cfg, name))
    p = cfg.softmin_sharpness
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not p > 0:
        raise ValueError(
            f"RidgeBetaConfig.softmin_sharpness must be > 0 (inf = CAM); got {p!r}")
    if not cfg.frx1 > cfg.frx0:
        raise ValueError(
            f"RidgeBetaConfig needs frx1 > frx0 (CAM divides by frx1 - frx0); "
            f"got frx0={cfg.frx0!r}, frx1={cfg.frx1!r}")


def _one_ridge(mxdis, angll, anixy, hwdth, clngt, gbxar, *, col, cfg, dt,
               tracers):
    """Tendencies of ONE ridge (gw_drag.F90:2097-2140) for every column.

    ``col`` holds the shared column profiles (gw_prof output etc.); the ridge
    arrays are (ncol,).  Returns ``(du, dv, dT, dq, taux, tauy)``.
    """
    g, R_d, c_pd = constants.g, constants.R_d, constants.c_pd
    u, v, T = col["u"], col["v"], col["T"]
    zi, pmid, dp = col["zi"], col["pmid"], col["dp"]
    rhoi, ni, nm = col["rhoi"], col["ni"], col["nm"]
    ncol, nlev = u.shape
    wh, ww, wp = cfg.height_width_m, cfg.wind_width_ms, cfg.phase_width_rad
    psm = cfg.softmin_sharpness
    cap_eps = _TAUMIN_PA if cfg.taumin_ramp_width_pa == 0.0 else 0.0

    # ---- gw_rdg_calc: wavenumber and efficiency (static data, exact) ----
    mxdis = jnp.maximum(mxdis, 0.0)                     # gw_drag.F90:1857-1859
    kwv = _KWV_HWDTH_KM / (hwdth + _KWV_HWDTH_KM)       # [1/m], hwdth in km
    # GBXAR = 0 only on padded (ghost) cells: no drag there, never 0/0.
    has_box = gbxar > 0.0
    effgw = jnp.where(has_box, jnp.minimum(
        cfg.effgw_rdg_beta_max,
        cfg.effgw_rdg_beta * hwdth * clngt / jnp.where(has_box, gbxar, 1.0)), 0.0)
    active = (mxdis >= cfg.orohmin_m).astype(u.dtype)   # belowpeak: mxdis < orohmin -> 0

    # ---- gw_rdg_src: source layers k with zi(k+1) <= hdsp (hdsp = mxdis) ----
    hdsp = mxdis
    inc = _ge(hdsp[:, None] - zi[:, 1:], wh)            # (ncol, nlev)
    inc = inc.at[:, -1].set(1.0)                        # zi(pver+1) = 0 <= hdsp always
    wgt = inc * dp
    dpsrc = jnp.sum(wgt, axis=1)
    rsrc = jnp.sum(wgt * pmid / (R_d * T), axis=1) / dpsrc
    usrc = jnp.sum(wgt * u, axis=1) / dpsrc
    vsrc = jnp.sum(wgt * v, axis=1) / dpsrc
    nsrc = jnp.sum(wgt * nm, axis=1) / dpsrc

    # Ridge-normal direction (static), flipped downwind (traced sign).
    ragl = jnp.where(hdsp <= cfg.orohmin_m, 0.0, angll * math.pi / _HALF_TURN_DEG)
    xv0, yv0 = jnp.cos(ragl), -jnp.sin(ragl)
    ubm0 = u * xv0[:, None] + v * yv0[:, None]
    ubmsrc0 = usrc * xv0 + vsrc * yv0
    if ww == 0:
        s = jnp.where(ubmsrc0 >= 0.0, 1.0, -1.0)        # Fortran sign(1, x)
    else:
        s = sign_tanh(ubmsrc0, ww)
    xv, yv = s * xv0, s * yv0
    ubm = s[:, None] * ubm0
    U = _floor(s * ubmsrc0, _UBMSRC_MIN, ww)            # max(0.01, |ubmsrc|)
    ubi = jnp.concatenate(
        [ubm[:, :1], 0.5 * (ubm[:, :-1] + ubm[:, 1:]), ubm[:, -1:]], axis=1)

    nq = nsrc / (U + _U_OFFSET)
    m2src = (nq ** 2 - kwv ** 2) / nq ** 2
    G = _gt(m2src - cfg.orom2min, cfg.m2_width)         # wave (1) / blocked (0)
    Frx = hdsp * nsrc / U / cfg.fr_c
    ramp_x = (cfg.frx1 - Frx) / (cfg.frx1 - cfg.frx0)
    R = _clip01(ramp_x, cfg.froude_width)
    Fr1 = cfg.fr_c
    Fr2 = Fr1 + Fr1 * cfg.c_gammamax * anixy * R

    # ---- gw_rdg_belowpeak, wave regime (m2src > orom2min) ----
    dwv = Fr1 * U / nsrc
    ddw = Fr2 * U / nsrc
    hw = _cap(mxdis, dwv, wh)                           # hdspwv = min(mxdis, Fr1*U/N)
    hd = _cap(mxdis, ddw, wh)                           # hdspdw = min(mxdis, Fr2*U/N)
    tlb_w = _pos(mxdis - ddw, wh)                       # tlb = max(mxdis - ddw, 0)
    bwv_w = _pos(mxdis - dwv, wh)                       # bwv = max(mxdis - dwv, 0)
    tauoro = kwv * hw ** 2 * rsrc * nsrc * U
    taudsw = kwv * hd ** 2 * rsrc * nsrc * U
    LB = cfg.rdg_beta_cd_llb * anixy * kwv * rsrc * _LLB_HALF * U ** 2
    z = zi                                              # (ncol, nlev+1)
    below_peak = _gt(mxdis[:, None] - z, wh)            # zi < mxdis
    # tauoro on [bwv, mxdis), linear to taudsw on [tlb, bwv), taudsw plus
    # the blocking drag below tlb (CAM's expressions; bwv = tlb only where
    # hdspdw = hdspwv, i.e. taudsw = tauoro, so the empty ramp adds 0).
    lin = _pos(bwv_w[:, None] - z, wh) - _pos(tlb_w[:, None] - z, wh)
    den_bp = bwv_w - tlb_w
    ok_bp = den_bp > 0.0
    ramp_bp = jnp.where(ok_bp[:, None], (taudsw - tauoro)[:, None] * lin
                        / jnp.where(ok_bp, den_bp, 1.0)[:, None], 0.0)
    f_bp = below_peak * (tauoro[:, None] + ramp_bp
                         + LB[:, None] * _pos(tlb_w[:, None] - z, wh))

    # ---- gw_rdg_break_trap (no trapped waves, no smooth regimes) ----
    m2 = nm / (abs_tanh(ubm, ww) + _U_OFFSET)           # (ncol, nlev)
    # layer depth above tlb: CAM delz = min(zi(k)-zi(k+1), zi(k)-tlb) where zi(k) > tlb
    dzl = z[:, :-1] - z[:, 1:]
    above = _pos(z[:, :-1] - tlb_w[:, None], wh)
    contrib = m2 * _cap(dzl, above, wh)                 # layer phase increments
    phs_mid = jnp.cumsum(contrib[:, ::-1], axis=1)[:, ::-1]
    phs = jnp.concatenate([phs_mid, jnp.zeros((ncol, 1), u.dtype)], axis=1)
    S = _ge(phs - _PHASE_BREAK, wp)                     # (ncol, nlev+1)
    W = S - jnp.concatenate([S[:, 1:], jnp.zeros((ncol, 1), u.dtype)], axis=1)
    B = _gt(hd - hw, wh) * S[:, 0]                      # wave breaking occurs
    wbr = jnp.sum(W * z, axis=1)
    tausat_i = (cfg.fr_c ** 2 * kwv[:, None] * rhoi
                * abs_tanh(ubi, ww) ** 3 / ni)          # do_adjust_tauoro
    tausat_b = jnp.sum(W * tausat_i, axis=1) + (1.0 - S[:, 0]) * tauoro
    tauoro_a = (1.0 - B) * tauoro + B * _min_stress(tauoro, tausat_b, psm, 0.0)
    in_br = (_ge(z - tlb_w[:, None], wh) * _gt(wbr[:, None] - z, wh))
    den = wbr - tlb_w
    ok = den > 0.0
    frac = jnp.where(ok[:, None], (wbr[:, None] - z)
                     / jnp.where(ok, den, 1.0)[:, None], 0.0)
    f_br = tauoro_a[:, None] + (taudsw - tauoro_a)[:, None] * frac
    BR = B[:, None] * in_br
    f_wave = BR * f_br + (1.0 - BR) * f_bp
    P_wave = (B[:, None] * S
              + (1.0 - B)[:, None] * _gt(z - hdsp[:, None], wh))   # j <= src_level

    # ---- blocked regime: blocking drag below mxdis, src_level = 1 ----
    f_blk = LB[:, None] * _pos(mxdis[:, None] - z, wh)
    P_blk = jnp.zeros_like(z).at[:, 0].set(1.0)

    f = active[:, None] * (G[:, None] * f_wave + (1.0 - G)[:, None] * f_blk)
    P = G[:, None] * P_wave + (1.0 - G)[:, None] * P_blk

    # ---- gw_drag_prof (kwvrdg): stress bottom -> top ----
    if ww == 0:
        pos_i = (ubi > 0.0).astype(u.dtype)
    else:
        pos_i = step_rel(ubi, 1.0, ww)

    def stress_step(tau_below, j):
        a, b = pos_i[:, j], pos_i[:, j + 1]
        agree = a * b + (1.0 - a) * (1.0 - b)           # (ubmc > 0) .eqv. (ubi(k+1) > 0)
        tausat = kwv * rhoi[:, j] * abs_tanh(ubi[:, j], ww) ** 3 / ni[:, j] * agree
        tausat = zero_at_or_below(tausat, _TAUMIN_PA, cfg.taumin_ramp_width_pa)
        taudmp = zero_at_or_below(tau_below, _TAUMIN_PA, cfg.taumin_ramp_width_pa)
        tau_p = _min_stress(taudmp, tausat, psm, cap_eps)
        tau_j = P[:, j] * tau_p + (1.0 - P[:, j]) * f[:, j]
        return tau_j, tau_j

    _, tau_up = jax.lax.scan(stress_step, f[:, nlev], jnp.arange(nlev - 1, -1, -1))
    tau = jnp.concatenate([tau_up[::-1].T, f[:, nlev:]], axis=1)    # (ncol, nlev+1)
    tau = tau * effgw[:, None]                          # lapply_effgw = .true.

    # ---- gw_drag_prof tendency, top -> bottom ----
    lim = _UMCFAC * abs_tanh(ubm, ww) / dt              # umcfac*|c - ubm|/dt, c = 0

    rdel = 1.0 / dp                                     # Coords1D rdel (CAM multiplies by it)

    def tend_step(tau_top, j):
        # CAM's operation order: the constant-stress region above a limited
        # layer carries CAM's round-off (a negative ubtl keeps its magnitude
        # and doubles it per layer), so the hard limit matches it bit-closely.
        ubtl = g * (tau[:, j + 1] - tau_top) * rdel[:, j]
        mag = jnp.where(ubtl >= 0.0,
                        _min_stress(jnp.maximum(ubtl, 0.0), lim[:, j], psm, 0.0),
                        -ubtl)                          # |min(ubtl, lim)|
        mag = _min_stress(mag, jnp.full_like(mag, _TNDMAX), psm, 0.0)
        cmu = -ubm[:, j]
        if ww == 0:
            gwut = jnp.where(cmu >= 0.0, mag, -mag)     # Fortran sign(mag, c - ubm)
        else:
            gwut = sign_tanh(cmu, ww) * mag
        tau_below = tau_top + jnp.abs(gwut) * dp[:, j] / g
        return tau_below, (gwut, tau_below)

    _, (ubt, tau_lim) = jax.lax.scan(tend_step, tau[:, 0], jnp.arange(nlev))
    ubt = ubt.T                                         # (ncol, nlev)
    tau_out = jnp.concatenate([tau[:, :1], tau_lim.T], axis=1)
    du = ubt * xv[:, None]
    dv = ubt * yv[:, None]
    dttke = -ubm * ubt                                  # -(ubm - c)*gwut [J/kg/s]

    # ---- gw_ediff + gw_diff_tend, ktop..kbot = whole column ----
    egwdffi = gw_ediff(
        ubt[:, :, None], ubm, nm, jnp.zeros((ncol, 1), dtype=u.dtype), rhoi,
        pmid, 1.0 / dp, jnp.full((ncol,), nlev, dtype=jnp.int32), dt, g, R_d,
        0, nlev, cfg.prndl, jnp.inf,
    )
    a3, b3, c3 = gw_diff_tridiag_coeffs(egwdffi, rhoi, pmid, 1.0 / dp, dt, g, 0, nlev)
    dttdf = gw_diff_tend(col["dse"], a3, b3, c3, dt)
    dq = {k: gw_diff_tend(q, a3, b3, c3, dt) for k, q in tracers.items()}
    dT = (dttke + dttdf) / c_pd
    return du, dv, dT, dq, tau_out * xv[:, None], tau_out * yv[:, None]


def ridge_beta_gwd(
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
    config: RidgeBetaConfig,
    *,
    ridge: jax.Array | None = None,
    tracers: dict | None = None,
    return_stress: bool = False,
):
    """CAM6 beta-ridge orographic gravity-wave drag tendencies.

    Parameters
    ----------
    u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt, config
        Standard GWD backend signature; column arrays (ncol, nlev), k = 0
        top.  ``z_full``/``z_half`` are heights above the surface (CAM
        ``zm``/``zi``, ``z_half[:, -1] = 0``); ``rho`` feeds only the
        ``eps_gwd`` diagnostic; ``p_full`` and ``lat`` are unused (CAM's
        midpoint is the interface mean).
    ridge : (ncol, 6, nrdg)
        REQUIRED CAM topography ridge parameters per column, rows MXDIS [m],
        ANGLL [deg], ANIXY [1], HWDTH [km], CLNGT [km], GBXAR [km^2] (the
        last repeated per ridge); the first ``N_RDG_BETA`` ridges are used.
    tracers : dict[str, (ncol, nlev)] or None
        Per-mass mixing ratios diffused by the gravity-wave eddy diffusion;
        tendencies returned in ``GWDOutput.dq_dt``.
    return_stress : bool
        True returns ``(GWDOutput, (taux, tauy))``, CAM's ``taurx``/``taury``
        (ncol, nlev+1) [Pa] summed over ridges (interface 0 = model top).
    """
    if ridge is None:
        raise ValueError(
            "ridge_beta_gwd needs the per-column ridge parameters (CAM bnd_topo "
            "MXDIS/ANGLL/ANIXY/HWDTH/CLNGT/GBXAR); attach them with "
            "--gwd-ridge-file (legoesm.grids.topography.load_ridge_beta).")
    validate_ridge_beta_config(config)
    ridge = jnp.asarray(ridge, dtype=u.dtype)
    ncol, nlev = u.shape
    if ridge.ndim != 3 or ridge.shape[0] != ncol or ridge.shape[1] != 6:
        raise ValueError(
            f"ridge must be (ncol={ncol}, 6, nrdg); got {tuple(ridge.shape)}")
    if ridge.shape[2] < N_RDG_BETA:
        raise ValueError(
            f"ridge has {ridge.shape[2]} ridges per column; CAM6 uses "
            f"n_rdg_beta = {N_RDG_BETA}")
    g, R_d, c_pd = constants.g, constants.R_d, constants.c_pd
    pint = p_half
    pmid = 0.5 * (pint[:, :-1] + pint[:, 1:])
    dp = pint[:, 1:] - pint[:, :-1]
    rhoi, _ti, nm, ni = gw_prof(T, pmid, pint, c_pd, R_d, g, _N2MIN)
    col = dict(u=u, v=v, T=T, zi=z_half, pmid=pmid, dp=dp, rhoi=rhoi, ni=ni,
               nm=nm, dse=c_pd * T + g * z_full)
    tr = {} if tracers is None else dict(tracers)
    r = ridge[:, :, :N_RDG_BETA]

    def body(mx, an, ax, hw, cl, gb):
        return _one_ridge(mx, an, ax, hw, cl, gb, col=col, cfg=config, dt=dt,
                          tracers=tr)

    du, dv, dT, dq, tx, ty = jax.vmap(body, in_axes=(1, 1, 1, 1, 1, 1))(
        r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5])
    du, dv, dT = du.sum(0), dv.sum(0), dT.sum(0)
    tx, ty = tx.sum(0), ty.sum(0)
    dq_dt = {k: x.sum(0) for k, x in dq.items()} if tracers is not None else None

    dz = jnp.clip(jnp.abs(z_half[:, :-1] - z_half[:, 1:]), 1.0, None)
    eps_gwd = -jnp.sum(rho * (u * du + v * dv) * dz, axis=1)
    out = GWDOutput(du_dt=du, dv_dt=dv, dT_dt=dT, eps_gwd=eps_gwd, dq_dt=dq_dt)
    if return_stress:
        return out, (tx, ty)
    return out
