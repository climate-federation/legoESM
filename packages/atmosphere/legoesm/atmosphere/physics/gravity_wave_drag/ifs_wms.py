"""IFS 49r1 non-orographic gravity-wave drag: Warner-McIntyre-Scinocca (WMS).

ORACLE.  OpenIFS 49r1 (8f6f722) ``arpifs/phys_ec/gwdrag_wms.F90`` with the
settings of ``phys_ec/sugwwms.F90`` (one launch level at 450 hPa standard
pressure, launch flux 3.75e-3 Pa per azimuth, m* = 2000 m, C* = 1, NSLOPE = 1,
2p = 2, Gaussian equatorial reduction GGAUSSB = -0.25 over 20 deg, recompute
every GTPHYGWWMS) and ``GSSEC = 1e-12`` (sugwd.F90:161).  Scinocca (2003)
hydrostatic spectral scheme on 4 azimuths x 32 phase speeds: critical-level
filtering of the launched spectrum, Warner-McIntyre saturation, and a
momentum-deposition limiter.  :func:`wms_drag` ports GWDRAG_WMS in the
oracle's operation order and is checked against the running oracle in
``tests/atmosphere/test_ifs_wms_ozone_oracle.py``.

The launch level is static: :func:`wms_launch_level` mirrors SUGWWMS on the
model's standard full-level pressures (hybrid coordinate at p_s = 101325 Pa).

RULE 5 (vote V7, oracle_audit/ifs_port/wms_ozone/VOTES.md), all widths in
:class:`IFSWMSConfig` (0 = GWDRAG_WMS's hard form):
  N^2 floor        linear smooth_max, width ``n2_floor_rel_width * GSSEC``;
  critical speed   running smooth_max, width ``speed_width_m_s``;
  critical level   sigmoid_switch of (c - c_min), width ``speed_width_m_s``;
  saturation       act*smooth_min(F, Fs) + (1-act)*F, width rel*max(F, Fs);
  deposition cap   smooth_min/max, width ``deposit_rel_width * ZDFL``;
  mean deposited   (sum c dF + eps ZCRT_below)/(sum dF + eps), eps = 1e-12 * launch flux.
The grid-size factor stays hard (static geometry).

ICON 2026.10 (scheme ``icon_wms``, :func:`icon_wms_config`; votes G1-G14,
.physics-validator/icon_oracle/gwd_wms/port/RULES.md).  ICON's
``mo_gwd_wms.gwdrag_wms`` is this routine with 20 phase speeds from 0.25 m/s,
a constant launch flux ``tune_gfluxlaun`` = 2.5e-3 Pa (``icpl_gwd_prec = 0``: no
grid-size factor, no Gaussian), followed by ``mo_nwp_gw_interface``'s top-layer
x0.125 and ``SIGN(MIN(0.05, ABS(x)), x)`` tendency cap, recomputed every
``dt_gwd`` = 1200 s.  With every width 0 the port is bitwise with the compiled
ICON routine on the oracle's fixture columns (given geopotential, constants and
ptstep; x64, XLA SSE4_2, no algsimp; 72/72 arrays on 12 fixtures).  The returned
fluxes are ICON's raw ``pfluxu/v``: after the top factor and the cap the
tendencies are no longer their divergence (as in ICON).
KNOWN DIFFERENCES: (1) the cap is the C1 band clamp (``smooth_min_c1`` /
``smooth_max_c1``, exact outside a band of width ``tendency_cap_rel_width * cap``,
0.01; 0 = ICON's clip; vote G14), and the four widths
above apply as for IFS: per-column relative gap at ICON's default arms up to
6.1e-2 (critical-speed and saturation widths), 0.61 on a synthetic 4 Pa,
86400 s stress arm; the cap's band alone 4.5e-4 on a band fixture column (pre-cap
0.0499 m/s2, votes G15-G19); (2) frictional heating: ICON
NWP applies none, the lane kernel keeps the energy-exact heating below
(vote G6); (3) launch level from the lane's standard pressures, not ICON's
height-based reference pressure (index may differ by one, vote G8); (4) the
``lozpr`` precipitation / Gaussian launch-flux options and SPPT are not ported.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.smooth import (sigmoid_switch, smooth_max, smooth_max_c1, smooth_min,
                                 smooth_min_c1)

__physics_contract__ = {
    "summary": (
        "IFS 49r1 GWDRAG_WMS: Warner-McIntyre-Scinocca non-orographic "
        "gravity-wave drag (4 azimuths x 32 phase speeds, launched at 450 hPa)."
    ),
    "inputs": {
        "T": "K", "u": "m/s", "v": "m/s", "p_full": "Pa", "p_half": "Pa (index 0 = top)",
        "geo_full": "m2/s2 (full-level geopotential)", "lat": "rad",
        "pgaw": "1 (cell area / Earth surface area)",
    },
    "outputs": {
        "dudt": "m/s2", "dvdt": "m/s2",
        "flux_u": "Pa (vertical flux of zonal momentum on half levels)",
        "flux_v": "Pa",
    },
    "sign_convention": (
        "flux positive = upward flux of eastward (northward) momentum; "
        "dudt = g dflux/dp between the half levels bounding each full level. "
        "'conserves: momentum' is a property of the kernel: its dudt and dvdt are the "
        "divergence of the returned fluxes (ifs_wms, top_layer_factor 1, no cap). "
        "Under icon_wms (top_layer_factor 0.125, tendency_cap_m_s2 0.05) the top-layer "
        "tendency and the capped cells are changed after the kernel while the returned "
        "fluxes are not, so there the tendencies no longer close against the reported "
        "fluxes, as in ICON. The contract schema admits only a list for 'conserves', so "
        "the qualification is stated here."
    ),
    "conserves": ["momentum"],  # kernel property; qualified for icon_wms in sign_convention
    "differentiable": True,
    "reference": (
        "Scinocca 2003 (JAS 60); Orr et al. 2010 (J. Climate 23); "
        "OpenIFS 49r1 phys_ec/gwdrag_wms.F90, sugwwms.F90."
    ),
    "idealized_test": (
        "tests/atmosphere/test_ifs_wms_ozone_oracle.py: matches the running "
        "49r1 GWDRAG_WMS at rel 1e-12 (fp64) on the tier-2 audit columns; "
        "column momentum: sum(dudt dp/g) = -launch-level net flux."
    ),
}

__param_spec__ = {
    "IFSWMSConfig": {
        "scheme_key": "atm.gwd.IFSWMSConfig",
        "excluded": {
            "n2_floor_rel_width": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "speed_width_m_s": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "saturation_rel_width": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "deposit_rel_width": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "c_min_m_s": "numerics: phase-speed grid bound ZCIMIN (IFS 0.5, ICON 0.25), not a closure",
            "top_layer_factor": "numerics: ICON's top-layer tendency reduction (mo_nwp_gw_interface), not a closure",
            "tendency_cap_m_s2": "numerics: ICON's tendency limiter (mo_nwp_gw_interface), 0 = none",
            "tendency_cap_rel_width": "numerics: RULE 5 smoothing width of the tendency cap (vote G5)",
            "call_interval_s": "numerics: recompute interval (ICON dt_gwd), 0 = SUGWWMS GTPHYGWWMS rule",
        },
        "params": {
            "flux_launch_pa": {
                "units": "Pa", "bounds": (1.0e-3, 1.0e-2), "tunable_tier": 2, "transform": "sigmoid",
                "category": "gravity-wave source", "reference": "sugwwms.F90:110 GFLUXLAUN", "shape": None,
            },
            "c_star": {
                "units": "1", "bounds": (0.5, 2.0), "tunable_tier": 2, "transform": "sigmoid",
                "category": "gravity-wave saturation", "reference": "sugwwms.F90:122 GCSTAR (McLandress and Scinocca 2005)", "shape": None,
            },
            "m_star_length_m": {
                "units": "m", "bounds": (1000.0, 4000.0), "tunable_tier": 2, "transform": "sigmoid",
                "category": "gravity-wave source", "reference": "sugwwms.F90:123 GMSTAR_L (Scinocca 2003)", "shape": None,
            },
            "gauss_halfwidth_deg": {
                "units": "deg", "bounds": (10.0, 40.0), "tunable_tier": 2, "transform": "sigmoid",
                "category": "gravity-wave source", "reference": "sugwwms.F90:130 GGAUSSA", "shape": None,
            },
            "gauss_amplitude": {
                "units": "1", "bounds": (-0.5, 0.5), "tunable_tier": 2, "transform": "sigmoid",
                "category": "gravity-wave source", "reference": "sugwwms.F90:131 GGAUSSB", "shape": None,
            },
        },
    },
}

# --- GWDRAG_WMS fixed numerics (gwdrag_wms.F90) ---
_N_AZI = 4                 # IAZIDIM
_N_C = 32                  # INCDIM
_C_MIN = 0.50              # ZCIMIN [m/s]
_C_MAX = 100.0             # ZCIMAX [m/s]
_GAM = 0.25                # ZGAM (LGACALC = F)
_RAD_TO_DEG = 57.29577951  # ZRADTODEG (literal in the oracle)
_DX_MIN = 1.0e2            # [m]
_DXA = 1.0 / 29.0e3        # [1/m]
_DXB = 1.0 / 3.5e3         # [1/m]
_GSSEC = 1.0e-12           # [s^-2] sugwd.F90:161
_LAUNCH_P = 45000.0        # [Pa] sugwwms.F90:113 ZLAUNCHP(1)
_RHOUR = 3600.0            # [s] YOMCST RHOUR (exact conversion)
_CRT_EPS_REL = 1.0e-12     # vote V7: ZCRT fallback eps / launch flux
_MIN_NORM_WIDTH = 1.0e-8   # floor of a smoothing width / (|a|+|b|) (finite sharpness)

# --- ICON 2026.10 settings (mo_gwd_wms.f90, data_gwd.f90, mo_nwp_gw_interface.f90) ---
_ICON_N_C = 20             # incdim
_ICON_C_MIN = 0.25         # zcimin [m/s]
_ICON_FLUX_LAUNCH = 2.50e-3  # [Pa] tune_gfluxlaun default (mo_nwp_tuning_nml)
_ICON_TOP_FACTOR = 0.125   # top-layer tendency reduction (mo_nwp_gw_interface:261)
_ICON_TEND_CAP = 0.05      # [m/s2] |tendency| limiter (mo_nwp_gw_interface:272)
_ICON_DT_GWD = 1200.0      # [s] dt_gwd default (mo_nwp_phy_nml:204)
_ICON_MODULO_EPS = 10.0 * np.finfo(np.float64).eps  # isModulo threshold (10 dbl_eps)
_LAUNCH_FLUX_MODES = ("ifs", "constant")
WMS_SCHEMES = ("ifs_wms", "icon_wms")   # GWD scheme names served by this module


class IFSWMSConfig(NamedTuple):
    # --- launch spectrum (sugwwms.F90) ---
    flux_launch_pa: float = 3.75e-3
    c_star: float = 1.0
    m_star_length_m: float = 2000.0
    gauss_halfwidth_deg: float = 20.0
    gauss_amplitude: float = -0.25
    # --- numerics (RULE 5) ---
    n2_floor_rel_width: float = 0.01
    speed_width_m_s: float = 0.01
    saturation_rel_width: float = 0.01
    deposit_rel_width: float = 0.01
    # --- lane geometry (set at build time from the vertical coordinate) ---
    launch_level: int = 0      # SUGWWMS NLAUNCHL(1), 1-based; 0 = unset (refused)
    # --- ICON 2026.10 variant (defaults = IFS 49r1; icon_wms_config() sets ICON's) ---
    n_phase_speeds: int = _N_C          # INCDIM (ICON incdim 20)
    c_min_m_s: float = _C_MIN           # ZCIMIN (ICON 0.25)
    launch_flux_mode: str = "ifs"       # "ifs": grid-size factor + Gaussian; "constant": ICON lozpr = F
    top_layer_factor: float = 1.0       # ICON 0.125 on the model-top tendency
    tendency_cap_m_s2: float = 0.0      # ICON 0.05 |du/dt|, |dv/dt| limiter; 0 = none
    tendency_cap_rel_width: float = 0.01  # RULE 5 width / cap (vote G5); 0 = ICON's hard clip
    call_interval_s: float = 0.0        # ICON dt_gwd; 0 = SUGWWMS GTPHYGWWMS rule


def icon_wms_config(**overrides) -> IFSWMSConfig:
    """ICON 2026.10 NWP settings (``inwp_gwd = 1``, ``icpl_gwd_prec = 0``):
    20 phase speeds from 0.25 m/s, constant launch flux ``tune_gfluxlaun``
    (no grid-size factor, no Gaussian), top-layer tendency x 0.125, tendency
    cap 0.05 m/s2, recomputed every ``dt_gwd``.  m* = 2000 m, C* = 1, NSLOPE =
    1, 2p = 2 as IFS (data_gwd.f90 sugwwms)."""
    return IFSWMSConfig(flux_launch_pa=_ICON_FLUX_LAUNCH, n_phase_speeds=_ICON_N_C,
                        c_min_m_s=_ICON_C_MIN, launch_flux_mode="constant",
                        top_layer_factor=_ICON_TOP_FACTOR, tendency_cap_m_s2=_ICON_TEND_CAP,
                        call_interval_s=_ICON_DT_GWD)._replace(**overrides)


def wms_launch_level(stpre) -> int:
    """SUGWWMS ``NLAUNCHL(1)`` (sugwwms.F90:186-192), 1-based Fortran index:
    the smallest level >= 2 whose standard pressure exceeds 450 hPa."""
    stpre = np.asarray(stpre)
    nlev = stpre.shape[0]
    lev = nlev - 1
    for jk in range(nlev, 1, -1):
        if stpre[jk - 1] > _LAUNCH_P:
            lev = jk
    return lev


def wms_call_interval(dt: float, call_interval_s: float = 0.0) -> float:
    """SUGWWMS ``GTPHYGWWMS`` [s] (sugwwms.F90:144-156, NCONF = 1); with
    ``call_interval_s > 0`` ICON's ``dt_gwd`` rounded up to the next multiple
    of ``dt`` when it is not one (mo_atm_phy_nwp_config isModulo /
    roundToNextMultiple)."""
    if call_interval_s > 0.0:
        if math.fmod(call_interval_s, dt) > _ICON_MODULO_EPS:
            return float(math.floor(call_interval_s / dt + 1)) * dt
        return float(call_interval_s)
    gt = _RHOUR
    if dt >= _RHOUR:
        gt = 2.0 * dt
    return float(int(gt / dt)) * dt


def _spectrum(n_c=_N_C, c_min=_C_MIN):
    """Phase-speed grid ZCI/ZDCI (Scinocca 2003 eqs. 28-30), oracle op order, libm."""
    xmax, xmin = 1.0 / c_min, 1.0 / _C_MAX
    xran = xmax - xmin
    dx = xran / float(n_c - 1)
    x1 = xran / (math.exp(xran / _GAM) - 1.0)
    x2 = xmin - x1
    ci, dci = [], []
    for inc in range(1, n_c + 1):
        tx = float(inc - 1) * dx + xmin
        x = x1 * math.exp((tx - xmin) / _GAM) + x2
        c = 1.0 / x
        ci.append(c)
        dci.append(c * c * (x1 / _GAM) * math.exp((tx - xmin) / _GAM) * dx)
    return np.array(ci), np.array(dci)


def _azimuths():
    ang = 2.0 * math.pi / _N_AZI
    cos = [math.cos(float(i) * ang) for i in range(_N_AZI)]
    sin = [math.sin(float(i) * ang) for i in range(_N_AZI)]
    norm = 0.0
    for c in cos:
        norm += abs(c)
    return np.array(cos), np.array(sin), 2.0 * 1.0 / norm


def _sharp(w):
    return math.inf if (isinstance(w, (int, float)) and w == 0) else 1.0 / w


def _rel_smooth(op, hard, a, b, width):
    """``op`` (smooth_min/max) of absolute width ``width`` (vote V7 scales),
    evaluated on operands normalised by ``|a| + |b|`` so no exponent
    overflows; where both operands vanish the hard ``hard`` (where-before-
    divide, AD-safe)."""
    raw = jnp.abs(a) + jnp.abs(b)
    ok = raw > _safe_floor(a)           # scale**2 stays normal in the reverse pass
    scale = jnp.where(ok, raw, 1.0)
    # width in normalised units, floored at _MIN_NORM_WIDTH so the sharpness and
    # its reverse-pass derivative stay finite where ZDFL -> 0 against a finite cap
    wn = jnp.maximum(width / scale, _MIN_NORM_WIDTH)
    return jnp.where(ok, op(a / scale, b / scale, 1.0 / wn) * scale, hard(a, b))


def _safe_floor(x):
    """Smallest magnitude whose square is a normal number in ``x``'s dtype."""
    return math.sqrt(float(jnp.finfo(jnp.result_type(x)).tiny))


def _rel_smin(a, b, width):
    return _rel_smooth(smooth_min, jnp.minimum, a, b, width)


def _rel_smax(a, b, width):
    return _rel_smooth(smooth_max, jnp.maximum, a, b, width)


def _seqsum(x, axis):
    """Left-to-right sum (the oracle's DO-loop accumulation order)."""
    x = jnp.moveaxis(x, axis, 0)
    acc = jnp.zeros_like(x[0])
    for i in range(x.shape[0]):
        acc = acc + x[i]
    return acc


def wms_drag(T, u, v, p_full, p_half, geo_full, lat, pgaw, *, launch_level: int,
             dt_gw: float, cfg: IFSWMSConfig = IFSWMSConfig(),
             g: float = constants.g, R_d: float = constants.R_d,
             c_pd: float = constants.c_pd, radius: float = constants.R_earth):
    """GWDRAG_WMS (gwdrag_wms.F90:203-614).  Arrays ``(ncol, nlev)`` top to
    bottom (``p_half``: ``(ncol, nlev+1)``); ``launch_level`` = SUGWWMS
    ``NLAUNCHL(1)`` (1-based); ``dt_gw`` = GTPHYGWWMS.
    Returns ``dudt, dvdt, flux_u, flux_v`` (fluxes on the ``nlev+1`` halves)."""
    T, u, v = jnp.asarray(T), jnp.asarray(u), jnp.asarray(v)
    ncol, nlev = T.shape
    L = launch_level - 1                      # 0-based ILAUNCH
    hard = all(w == 0.0 for w in (cfg.n2_floor_rel_width, cfg.speed_width_m_s,
                                  cfg.saturation_rel_width, cfg.deposit_rel_width))
    if cfg.launch_flux_mode not in _LAUNCH_FLUX_MODES:
        raise ValueError(f"IFSWMSConfig.launch_flux_mode {cfg.launch_flux_mode!r} unknown; "
                         f"expected one of {_LAUNCH_FLUX_MODES}")
    ci_np, dci_np = _spectrum(cfg.n_phase_speeds, cfg.c_min_m_s)
    n_c = ci_np.shape[0]
    ci, dci = jnp.asarray(ci_np, T.dtype), jnp.asarray(dci_np, T.dtype)
    cosa_np, sina_np, az_fct = _azimuths()
    cosa, sina = jnp.asarray(cosa_np, T.dtype), jnp.asarray(sina_np, T.dtype)
    ms = 2.0 * math.pi / cfg.m_star_length_m

    # half-level T, u, v (index k = half level above full level k; k=0 -> full)
    th = jnp.concatenate([T[:, :1], 0.5 * (T[:, :-1] + T[:, 1:])], axis=1)
    uh = jnp.concatenate([u[:, :1], 0.5 * (u[:, :-1] + u[:, 1:])], axis=1)
    vh = jnp.concatenate([v[:, :1], 0.5 * (v[:, :-1] + v[:, 1:])], axis=1)
    cons1 = 1.0 / R_d
    cons2 = g ** 2 / c_pd
    delp_geo = geo_full[:, 1:] - geo_full[:, :-1]                  # k = 1..nlev-1
    rho = p_half[:, 1:nlev] * cons1 / th[:, 1:]
    n2 = cons2 / th[:, 1:] * (1.0 + c_pd * (T[:, 1:] - T[:, :-1]) / delp_geo)
    n2 = smooth_max(n2, jnp.full_like(n2, _GSSEC), _sharp(cfg.n2_floor_rel_width * _GSSEC))
    bvf = jnp.sqrt(n2)
    # pad index 0 (never read; ones, not NaN, so no NaN reaches a cotangent)
    # so arrays are indexed like the oracle's JK (k = 1..nlev-1 valid)
    rho = jnp.concatenate([jnp.ones((ncol, 1), T.dtype), rho], axis=1)
    bvf = jnp.concatenate([jnp.ones((ncol, 1), T.dtype), bvf], axis=1)

    ul = cosa[None, :] * uh[:, L, None] + sina[None, :] * vh[:, L, None]      # (ncol, azi)
    bvfl = bvf[:, L]
    ui = (cosa[None, None, :] * uh[:, :, None] + sina[None, None, :] * vh[:, :, None]
          - ul[:, None, :])                                                   # (ncol, nlev, azi)
    fct = rho / bvf                                                           # (ncol, nlev)

    # launch spectrum (NSLOPE = 1, LGSATL = F)
    bvfl4 = bvfl ** 4
    cin4 = (ms * ci) ** 4
    flux1 = fct[:, L, None] * bvfl4[:, None] * ci[None, :] / (bvfl4[:, None] + cin4[None, :])
    pu_launch = _seqsum(flux1 * dci[None, :], axis=1)

    if cfg.launch_flux_mode == "constant":     # ICON lozpr = F: zfluxlaun = gfluxlaun
        fluxlaun = jnp.full((ncol,), cfg.flux_launch_pa, T.dtype)
    else:
        dxg = jnp.maximum(_DX_MIN, 2.0 * radius * jnp.sqrt(math.pi * jnp.asarray(pgaw)))
        dxs = 1.0 - jnp.minimum(1.0, jnp.arctan((jnp.maximum(1.0 / dxg, _DXA) - _DXA) / (_DXB - _DXA)))
        fluxlaun = cfg.flux_launch_pa * dxs
        latdeg = lat * _RAD_TO_DEG
        gauss = cfg.gauss_amplitude * jnp.exp((-(latdeg * latdeg))
                                              / (2.0 * cfg.gauss_halfwidth_deg * cfg.gauss_halfwidth_deg))
        fluxlaun = (1.0 + gauss) * fluxlaun
    fnorm = fluxlaun / pu_launch
    fct = fnorm[:, None] * fct
    flux0 = jnp.broadcast_to((fnorm[:, None] * flux1)[:, :, None], (ncol, n_c, _N_AZI))

    s_speed = _sharp(cfg.speed_width_m_s)
    crt_eps = 0.0 if hard else _CRT_EPS_REL * fluxlaun[:, None] + _safe_floor(T)

    def down(carry, k):
        cimin, act, flux, crt_below = carry
        uik = ui[:, k, :]
        cimin = smooth_max(cimin, uik, s_speed)
        x = ci[None, :, None] - cimin[:, None, :]
        if hard:
            atmp = 0.5 + jnp.where(x >= 0.0, 0.5, -0.5)
        else:
            atmp = sigmoid_switch(x, s_speed)
        acc = act - atmp
        act = atmp
        dfl = _seqsum(acc * flux * dci[None, :, None], axis=1)
        num = _seqsum(ci[None, :, None] * acc * flux * dci[None, :, None], axis=1)
        if hard:
            safe = jnp.where(dfl > 0.0, dfl, 1.0)
            crt = jnp.where(dfl > 0.0, (0.0 + num) / safe, crt_below)
        else:
            den = dfl + crt_eps
            ok = den > _safe_floor(den)           # zero-flux column: keep ZCRT_below
            crt = jnp.where(ok, (num + crt_eps * crt_below) / jnp.where(ok, den, 1.0), crt_below)
        fluxs = (cfg.c_star * fct[:, k, None, None]
                 * (ci[None, :, None] - uik[:, None, :]) ** 2 * (1.0 / ci)[None, :, None])
        if hard:
            dep = act * (flux - fluxs)
            flux = jnp.where(dep > 0.0, fluxs, flux)
        else:
            if cfg.saturation_rel_width == 0:
                fsat = jnp.minimum(flux, fluxs)
            else:   # V7: width 0.01 * max(F, Fs)
                fsat = _rel_smin(flux, fluxs, cfg.saturation_rel_width
                                 * jnp.maximum(jnp.abs(flux), jnp.abs(fluxs)))
            flux = act * fsat + (1.0 - act) * flux
        pu = _seqsum(act * flux * dci[None, :, None], axis=1)
        return (cimin, act, flux, crt), (dfl, crt, pu)

    carry0 = (jnp.full((ncol, _N_AZI), cfg.c_min_m_s, T.dtype), jnp.ones((ncol, n_c, _N_AZI), T.dtype),
              flux0, jnp.zeros((ncol, _N_AZI), T.dtype))
    ks = jnp.arange(L - 1, 0, -1)                      # oracle JK = ILAUNCH-1 .. 2
    _, (dfl_s, crt_s, pu_s) = jax.lax.scan(down, carry0, ks)
    # assemble on 0-based levels 0..L (index 0 and L hold the oracle's initial zeros / launch)
    zeros = jnp.zeros((1, ncol, _N_AZI), T.dtype)
    dfl = jnp.concatenate([zeros, dfl_s[::-1], zeros], axis=0)       # (L+1, ncol, azi)
    crt = jnp.concatenate([zeros, crt_s[::-1], zeros], axis=0)
    pu = jnp.concatenate([zeros, pu_s[::-1],
                          jnp.broadcast_to(fluxlaun[None, :, None], (1, ncol, _N_AZI))], axis=0)

    rgpts = 1.0 / (g * dt_gw)
    s_dep_rel = cfg.deposit_rel_width

    def limit(cngl, k):
        ulm = cosa[None, :] * u[:, k, None] + sina[None, :] * v[:, k, None] - ul
        d = dfl[k - 1] + cngl
        cap = 2.0 * (p_full[:, k - 1, None] - p_full[:, k, None]) * (crt[k - 1] - ulm) * rgpts
        if hard:
            dft = jnp.maximum(jnp.minimum(d, cap), 0.0)
        else:
            if s_dep_rel == 0:
                dft = jnp.maximum(jnp.minimum(d, cap), 0.0)
            else:   # V7: width 0.01 * ZDFL on both clamps (ZDFL >= 0)
                w = s_dep_rel * d
                dft = _rel_smax(_rel_smin(d, cap, w), jnp.zeros_like(d), w)
        cngl = d - dft
        return cngl, cngl

    _, cngl_s = jax.lax.scan(limit, jnp.zeros((ncol, _N_AZI), T.dtype), jnp.arange(1, L + 1))
    pu = pu.at[1:].add(-cngl_s)

    fu = _seqsum(pu * az_fct * cosa[None, None, :], axis=2)          # (L+1, ncol)
    fv = _seqsum(pu * az_fct * sina[None, None, :], axis=2)
    fu = fu.at[0].set(0.0).T
    fv = fv.at[0].set(0.0).T
    pad = jnp.zeros((ncol, nlev + 1 - (L + 1)), T.dtype)
    flux_u = jnp.concatenate([fu, pad], axis=1)                      # (ncol, nlev+1)
    flux_v = jnp.concatenate([fv, pad], axis=1)
    rdp = g / (p_half[:, 1:] - p_half[:, :-1])
    lev = jnp.arange(nlev) <= L
    dudt = jnp.where(lev, (flux_u[:, 1:] - flux_u[:, :-1]) * rdp, 0.0)
    dvdt = jnp.where(lev, (flux_v[:, 1:] - flux_v[:, :-1]) * rdp, 0.0)
    if cfg.top_layer_factor != 1.0:       # ICON mo_nwp_gw_interface:261-262
        dudt = dudt.at[:, 0].set(cfg.top_layer_factor * dudt[:, 0])
        dvdt = dvdt.at[:, 0].set(cfg.top_layer_factor * dvdt[:, 0])
    if cfg.tendency_cap_m_s2 > 0.0:       # ICON :271-274 SIGN(MIN(cap, ABS(x)), x); votes G5, G14
        cap = cfg.tendency_cap_m_s2
        w_cap = cfg.tendency_cap_rel_width * cap   # C1 band: exact outside |x -+ cap| < w/2
        dudt = smooth_max_c1(smooth_min_c1(dudt, cap, w_cap), -cap, w_cap)
        dvdt = smooth_max_c1(smooth_min_c1(dvdt, cap, w_cap), -cap, w_cap)
    return dudt, dvdt, flux_u, flux_v


def wms_heating(u, v, dudt, dvdt, dt: float, c_pd: float = constants.c_pd):
    """Frictional heating of the WMS tendencies applied over a step ``dt`` [s].

    49r1 (callpar.F90:1357-1358) uses ``-(u dudt + v dvdt)/c_pd`` with the
    current winds, which returns the kinetic-energy loss only to O(dt).  This
    port uses the energy-exact form for the applied step (vote V11b, a
    DEPARTURE from 49r1, energy conservation outranking oracle fidelity):
    ``-(u dudt + v dvdt + 0.5 dt (dudt^2 + dvdt^2)) / c_pd``, so that
    ``c_pd dT = -(KE(u + dt dudt) - KE(u))`` exactly per unit mass."""
    return -(u * dudt + v * dvdt + 0.5 * dt * (dudt * dudt + dvdt * dvdt)) * (1.0 / c_pd)


def wms_carry_shape(ncol: int, nlev: int) -> tuple:
    """GWD carry of the lane kernel: ``[:, :nlev, 0/1]`` the retained u/v
    tendencies (callpar YDVARS%NOGW), ``[:, nlev, 0]`` the time [s] since the
    last recompute at the start of the step."""
    return (ncol, nlev + 1, 2)


_FIRST_CALL_ELAPSED_S = 1.0e30   # seed: exceeds any interval, so step 1 recomputes


def wms_carry_seed(ncol: int, nlev: int, dtype=None):
    """Seed so the first step recomputes (callpar.F90:1340 NSTEP == NSTART)."""
    c = jnp.zeros(wms_carry_shape(ncol, nlev), dtype=dtype)
    return c.at[:, nlev, 0].set(_FIRST_CALL_ELAPSED_S)


def ifs_wms_gwd(u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
                config: IFSWMSConfig, spectrum_in, *, cell_area=None,
                g: float = constants.g, c_pd: float = constants.c_pd,
                radius: float = constants.R_earth):
    """GWD lane kernel for the WMS scheme (callpar.F90:1337-1361).

    Recomputes :func:`wms_drag` when the time since the last call reaches
    GTPHYGWWMS (and on the first step), otherwise re-applies the retained
    u/v tendencies carried in ``spectrum_in`` (:func:`wms_carry_shape`).
    Heating every step from the current winds, energy-exact for the step
    (:func:`wms_heating`, vote V11b).  ``cell_area`` [m2] gives PGAW (A17).
    Precipitation is not passed: unused at NGAUSS = 2 (vote G4).
    Returns ``(GWDOutput, carry_out)``."""
    from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput
    if config.launch_level < 2:
        raise ValueError("ifs_wms: IFSWMSConfig.launch_level is unset; the lane "
                         "builder sets it from the vertical coordinate (SUGWWMS).")
    if cell_area is None:
        raise ValueError("ifs_wms needs the per-column cell area (PGAW, A17); "
                         "this lane does not supply it.")
    ncol, nlev = u.shape
    gt = wms_call_interval(float(dt), config.call_interval_s)
    elapsed = spectrum_in[:, nlev, 0]
    pgaw = cell_area / (4.0 * math.pi * radius * radius)

    def _recompute(_):
        du, dv, _, _ = wms_drag(T, u, v, p_full, p_half, g * z_full, lat, pgaw,
                                launch_level=config.launch_level, dt_gw=gt,
                                cfg=config, g=g, c_pd=c_pd, radius=radius)
        return du, dv

    def _keep(_):
        return spectrum_in[:, :nlev, 0], spectrum_in[:, :nlev, 1]

    # one recompute decision per call (all columns share the model clock)
    due = elapsed[0] >= gt - 0.5 * dt
    du, dv = jax.lax.cond(due, _recompute, _keep, None)
    new_elapsed = jnp.where(due, dt, elapsed + dt)
    carry = jnp.concatenate(
        [jnp.stack([du, dv], axis=-1),
         jnp.stack([new_elapsed, jnp.zeros_like(new_elapsed)], axis=-1)[:, None, :]],
        axis=1)
    dT = wms_heating(u, v, du, dv, dt, c_pd=c_pd)
    dp = p_half[:, 1:] - p_half[:, :-1]
    eps = jnp.sum(c_pd * dT * dp, axis=1) / g
    return GWDOutput(du_dt=du, dv_dt=dv, dT_dt=dT, eps_gwd=eps, dq_dt=None), carry
