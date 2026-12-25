"""ICON 2026.10 NWP sub-grid orography drag (COSMO Lott-Miller, ``mo_sso_cosmo``).

ORACLE.  ICON release-2026.10-public 7de853356c ``src/atm_phy_schemes/mo_sso_cosmo.f90``
(``sso``, ``sso_setup``, ``gw_stress``, ``gw_profil``), the Lott and Miller (1997)
scheme as extracted from COSMO: low-level blocking drag below the envelope top, a
gravity-wave stress launched from the blocked-layer top, a wave-Richardson-number
saturation profile with critical-level absorption and low-level wave breaking.
:func:`icon_sso_drag` ports ``sso`` in the oracle's operation order; the hard form
(every width 0) matches the compiled oracle bitwise in fp64
(``.physics-validator/icon_oracle/sso_cosmo``, RULES.md there).  Standalone port
(vote S1): no driver wiring, no dispatch entry.

Inputs follow ICON's call (``mo_nwp_gw_interface``): ``geo_full`` is the full-level
geopotential ABOVE GROUND (``geopot_agl``) and ``geo_sfc`` the surface value (ICON
passes 0).  Levels are top (index 0) to bottom; ``p_half`` has ``nlev + 1`` entries.
``lat_mask`` is ICON's ``sso_lat_mask`` (:func:`icon_sso_lat_mask`), ``sfcfric_fac``
ICON's data-assimilation surface-friction factor (1 without DA coupling).

Level selection (vote D3).  ``kknu``/``kknu2``/``mknub``/``mknul`` (first levels
above 4/3/2/1 x the SSO standard deviation), ``mi3h``, ``lo_sso``, ``lo_sso_gwd``,
the ``minsso_gwd`` ramp and the floors on fixed SSO fields are exact: in ICON they
compare the FIXED height-coordinate metric with fixed external fields.  A lane that
passes a traced geopotential (pressure coordinate) makes them piecewise constant in
state.  ``mi3h = MIN(ke-2, kknu)`` per column (vote D2): ICON's CPU build takes the
minimum over the nproma block, its OpenACC build keeps ``ke/3``; the port is the
CPU build at nproma = 1, so columns are independent.

RULE 5 (votes D4, D5), widths in :class:`IconSSOConfig`, 0 = the oracle's hard form:
  floor_rel_width        every MAX/MIN of a traced value against a floor or another
                         traced value (N^2 >= 1e-12, speed floors 0.1 m/s, projected
                         wind clamp, Ri >= Rcrit, MAX(znorm, 1e-12), the envelope-top
                         geopotential floor): ``max_rel``; MIN(tau, tau_below) one-sided,
                         exact for tau >= tau_below (vote E1): ``positive_part_rel``;
  positive_part_rel_width  MAX(0, 2 - 1/ratio) (scale 2), MAX(0, 3 stdh - zblock)
                         (scale 3 stdh): ``positive_part_rel``; also the C1 width of
                         the soft-path square root of the blocking depth profile (E2);
  speed_width_m_s        the |u| < 0.1 m/s window before ATAN(v/u) (blocked flow and
                         per level) and the critical-level indicator (projected wind
                         < 0.1 m/s): one-sided ``step_rel`` bands [m/s];
  crossing_rel_width     the envelope top kkenvh (Froude integral > Gfrcrit), the
                         breaking top kkcrith (integral > 1.5), wave-Ri < Rcrit,
                         tau_below < 1e-7: ``step_rel`` relative to the threshold;
  tendency_cap_rel_width the 20/3600 m/s^2 cap on the top three levels: two one-sided
                         positive-part bands (``_cap``; exact inside, exactly +-cap
                         outside, band min(w, 1)) (vote HH1).
The integer levels kkenvh / kkcrith / kcrit become monotone soft level masks of the
continuous crossing quantity; index lookups are sums with one-hot weights (the
differences of the mask).  At width 0 the literal integer code runs.

KNOWN DIFFERENCES (hard form = oracle bitwise; see RULES.md):
  1. Smoothing at the default widths (all 0.01, production setting): max over
     tendencies and surface stress of |smooth - hard| / max|hard| per column is
     <= 3.3e-16 on the 14 ICON-default columns, 7e-21 on the 7 enhanced-drag L60
     columns, 1.2e-15 on the strong-drag columns (rounding; the tendency cap is
     exact inside its band), and up to 0.88 on the 9 band-landing columns, whose
     switch arguments sit mid-band by construction (calm-window edge 0.88,
     Froude crossing 0.86, Phillips ratio 0.36, zeff 0.44, top-level tendency
     cap 4.5e-4, Ri shear floor 1.5e-4, critical level 3.4e-8).  Per column in
     ``tests/atmosphere/physics/unit/icon_sso_smooth_gaps.json``; every width at 0
     recovers the oracle bitwise.  The one-sided MIN(tau, tau_below) keeps the
     gw_profil stress within [MIN(tau, tau_below), tau_below], so non-negative and
     non-increasing upward, as in the hard form.
  2. ``mi3h`` per column (above); ICON CPU with nproma > 1 can differ in columns
     whose ``kknu`` is not the block minimum and whose ``kknu2``/``mknub`` lie below
     the block's ``mi3h``.
  3. ``pvdis_sso`` is not returned: ``zvidis`` is never accumulated, ICON's is 0.
  4. ``psso_gamma`` is INTENT(INOUT) in ICON (floored in place to 1e-7); the port
     floors a copy.
  5. SUGWD returns the static phy_params assignments using the same tuning
     defaults as IconSSOConfig. It is a setup API independent of the drag call.
  6. ``mo_nwp_gw_interface``'s top-level x0.125 and height-dependent ``ssolim`` cap are not
     applied here: ``icon_slowphys_interface.icon_sso_interface_post`` ports them.  Not
     ported: ``sfcfric_fac``'s producer (DA increments).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics._shared import scaled_buoyancy
from legoesm.core.smooth import (
    max_rel,
    positive_part_rel,
    sqrt_c1,
    step_rel,
    validate_smoothing_width,
)
from legoesm.grids.topography import SSOFields

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON 2026.10 NWP sub-grid orography drag (COSMO Lott-Miller 1997, "
        "mo_sso_cosmo): low-level blocking + orographic gravity-wave stress profile."
    ),
    "inputs": {
        "p_full": "Pa", "p_half": "Pa (index 0 = model top)", "geo_full": "m2/s2 (above ground)",
        "geo_sfc": "m2/s2", "T": "K", "u": "m/s", "v": "m/s",
        "sso": "SSOFields(std m, gamma 1, theta rad, sigma 1)", "lat_mask": "1", "sfcfric_fac": "1",
        "dt": "s",
    },
    "outputs": {
        "dudt": "m/s2", "dvdt": "m/s2",
        "taux_sfc": "Pa (surface value of the column flux of u-momentum)", "tauy_sfc": "Pa",
        "k_envelope": "1-based level index of the envelope top (ICON ktop_envel)",
    },
    "sign_convention": (
        "flux(k+1) = flux(k) - dudt(k) (p_half(k+1) - p_half(k)) / g from 0 at the top; "
        "taux_sfc = flux at the surface (ICON str_u_sso)."
    ),
    "conserves": ["momentum"],
    "differentiable": True,
    "reference": (
        "Lott and Miller 1997 (QJRMS 123); ICON 2026.10 src/atm_phy_schemes/mo_sso_cosmo.f90."
    ),
    "idealized_test": (
        "tests/atmosphere/physics/unit/test_icon_sso.py: hard form bitwise vs the compiled "
        "ICON oracle on banked fixture columns (lo_sso off/on, blocking, breaking, critical "
        "levels, calm low-level wind, top-level cap)."
    ),
}

__param_spec__ = {
    "IconSSOConfig": {
        "scheme_key": "atm.gwd.IconSSOConfig",
        "excluded": {
            "gkdrag": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "gkdrag_enh": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "gkwake": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "grcrit": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "grcrit_enh": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "gfrcrit": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "minsso_m": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "minsso_gwd_m": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "blockred": "ICON nwp_tuning_nml default; tiers/bounds pending wiring (E5)",
            "floor_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote D5)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote D5)",
            "speed_width_m_s": "RULE 5 smoothing width (numerics), not trainable (vote D5)",
            "crossing_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote D5)",
            "tendency_cap_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote D5)",
        },
        "params": {},
    },
}

# --- mo_sso_cosmo security constants (mo_sso_cosmo.f90:95-97) ---
_GVSEC = 0.10              # [m/s] Gvsec
_GSSEC = 1.0e-12           # [1/s2] Gssec
_GTSEC = 1.0e-07           # [Pa] Gtsec (also the anisotropy floor)
# --- Lott-Miller (1997) Phillips parameters B, C (mo_sso_cosmo.f90:890-891) ---
_PB1, _PB2 = 0.18, 0.04
_PC1, _PC2 = 0.48, 0.3
# --- fixed numerics of sso / sso_setup ---
_TEND_CAP = 20.0 / 3600.0  # [m/s2] cap on the top three levels (mo_sso_cosmo.f90:397)
_N_CAPPED = 3              # levels j3 < 4
_FR_CRITH = 1.5            # breaking-top integral threshold (mo_sso_cosmo.f90:1042)
_RAMP_MIN = 0.1            # [m] MAX(0.1, minsso_gwd) in the GWD ramp (mo_sso_cosmo.f90:1184)
_LAT_N, _LAT_S = 60.0, 30.0  # [deg] sso_lat_mask bands (mo_nwp_phy_init.f90:440-449)


class IconSSOConfig(NamedTuple):
    # --- ICON nwp_tuning_nml defaults (mo_nwp_tuning_nml.f90:446-462) ---
    gkdrag: float = 0.075        # tune_gkdrag
    gkdrag_enh: float = 0.075    # tune_gkdrag_enh (= tune_gkdrag)
    gkwake: float = 1.5          # tune_gkwake
    grcrit: float = 0.25         # tune_grcrit
    grcrit_enh: float = 0.25     # tune_grcrit_enh (= tune_grcrit)
    gfrcrit: float = 0.4         # tune_gfrcrit
    minsso_m: float = 10.0       # tune_minsso [m]
    minsso_gwd_m: float = 0.0    # tune_minsso_gwd [m]
    blockred: float = 100.0      # tune_blockred
    # --- numerics (RULE 5, vote D5); 0 = oracle hard form ---
    floor_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    speed_width_m_s: float = 0.01
    crossing_rel_width: float = 0.01
    tendency_cap_rel_width: float = 0.01


WIDTH_FIELDS = ("floor_rel_width", "positive_part_rel_width", "speed_width_m_s",
                "crossing_rel_width", "tendency_cap_rel_width")
ICON_SSO_HARD_LIMIT = {k: 0.0 for k in WIDTH_FIELDS}


# SUGWD pressure thresholds (Pa), mo_cuparameters.f90:2145–2216.
_GWD_BOTTOM_P, _GWD_TOP_P = 75000.0, 9.9
_GWD_LIMIT_P, _GWD_SHORT_LIMIT_P = 5000.0, 1000.0
_GWD_SHORT_LEVELS = 19


def icon_sugwd(klev: int, pmean, tune: IconSSOConfig = IconSSOConfig()) -> dict[str, int | float]:
    """Static ICON SUGWD setup (mo_cuparameters.f90:2063–2240).

    Takes a top-to-bottom full-level reference-pressure profile in Pa and
    returns the 1-based indices and tuning values assigned to phy_params.
    """
    nktopg = klev
    for jk in range(klev, 0, -1):
        if pmean[jk - 1] >= _GWD_BOTTOM_P:
            nktopg = jk

    ngwdtop = 1
    for jk in range(1, klev + 1):
        if pmean[jk - 1] < _GWD_TOP_P:
            ngwdtop = jk

    phy_params = dict(
        nktopg=nktopg, ngwdtop=ngwdtop,
        gkdrag=float(tune.gkdrag), gkdrag_enh=float(tune.gkdrag_enh), gkwake=float(tune.gkwake),
        grcrit=float(tune.grcrit), grcrit_enh=float(tune.grcrit_enh), gfrcrit=float(tune.gfrcrit),
        minsso=float(tune.minsso_m), minsso_gwd=float(tune.minsso_gwd_m), blockred=float(tune.blockred),
    )

    limit = _GWD_LIMIT_P if klev > _GWD_SHORT_LEVELS else _GWD_SHORT_LIMIT_P
    ngwdlim = 0
    for jk in range(klev, 0, -1):
        if pmean[jk - 1] >= limit:
            ngwdlim = jk
    phy_params["ngwdlim"] = ngwdlim
    return phy_params


class IconSSOOutput(NamedTuple):
    dudt: jax.Array        # (ncol, nlev) [m/s2]
    dvdt: jax.Array        # (ncol, nlev) [m/s2]
    taux_sfc: jax.Array    # (ncol,) [Pa]
    tauy_sfc: jax.Array    # (ncol,) [Pa]
    k_envelope: jax.Array  # (ncol,) int32, 1-based (ICON mkenvh)


# Transcendental hooks: the oracle test swaps in glibc (XLA's are not glibc's).
_atan = jnp.arctan
_sin = jnp.sin
_cos = jnp.cos


def icon_sso_lat_mask(lat_rad) -> np.ndarray:
    """ICON ``sso_lat_mask`` (mo_nwp_phy_init.f90:439-450, vote D6): 0 poleward of
    60N and 30S, 1 over 0-30N, cos(3 (lat - 30 deg)) over 30-60N and cos(3 lat) over
    30S-0, in ICON's operation order (static, NumPy, CPython libm = glibc)."""
    rad2deg = 180.0 / math.pi
    out = []
    for lat in np.asarray(lat_rad, dtype=np.float64).ravel().tolist():
        zlat = lat * rad2deg
        if zlat > _LAT_N:
            m = 0.0
        elif zlat > _LAT_S:
            m = math.cos(3.0 * (zlat - _LAT_S) / rad2deg)
        elif zlat > 0.0:
            m = 1.0
        elif zlat > -_LAT_S:
            m = math.cos(3.0 * zlat / rad2deg)
        else:
            m = 0.0
        out.append(m)
    return np.asarray(out, dtype=np.float64).reshape(np.shape(lat_rad))


def icon_sso_widths(cfg: IconSSOConfig) -> dict:
    w = {k: getattr(cfg, k) for k in WIDTH_FIELDS}
    for k, v in w.items():
        validate_smoothing_width(k, v)
    return w


class _Sw:
    """Switch helpers: each family hard (literal oracle expression) at width 0."""

    def __init__(self, w):
        self.wf, self.wp = w["floor_rel_width"], w["positive_part_rel_width"]
        self.ws, self.wc = w["speed_width_m_s"], w["crossing_rel_width"]
        self.wt = w["tendency_cap_rel_width"]

    def max(self, a, b):
        return jnp.maximum(a, b) if self.wf == 0 else max_rel(a, b, self.wf)

    def min_below(self, a, b):
        """MIN(a, b) one-sided (vote E1): exact for ``a >= b`` (the non-breaking levels,
        where ``a`` equals ``b`` up to rounding), exact ``a`` below ``b (1 - w)``."""
        if self.wf == 0:
            return jnp.minimum(a, b)
        return b - positive_part_rel(b - a, b, self.wf)

    def pos(self, x, scale):
        return jnp.maximum(0.0, x) if self.wp == 0 else positive_part_rel(x, scale, self.wp)

    def window(self, x):
        """``x < Gvsec .AND. x >= -Gvsec`` (bool) / its one-sided C1 band (float)."""
        if self.ws == 0:
            return (x < _GVSEC) & (x >= -_GVSEC)
        return step_rel(x + _GVSEC, 1.0, self.ws) * step_rel(_GVSEC - x, 1.0, self.ws)

    @staticmethod
    def below(x, thr, scale, width):
        """``x < thr``: bool at width 0, else ``step_rel(thr - x, scale, width)``."""
        return x < thr if width == 0 else step_rel(thr - x, scale, width)

    def cap(self, x):
        if self.wt == 0:
            return jnp.copysign(jnp.minimum(jnp.abs(x), _TEND_CAP), x)
        return _cap(x, _TEND_CAP, self.wt)


def _sel(m, a, b):
    """``a`` where mask ``m`` else ``b``: ``where`` on a bool mask (hard), blend on a float one."""
    if m.dtype == jnp.bool_:
        return jnp.where(m, a, b)
    return m * a + (1.0 - m) * b


def _cap(x, c, w):
    """C1 clamp of ``x`` into [-c, c] by two one-sided positive-part bands (vote HH1): exact
    ``x`` on (-c(1 - w), c(1 - w)) (so exact 0), exactly +-c from +-c on, never beyond +-c.
    Band min(w, 1) so 0 stays exact at every accepted width."""
    w = min(w, 1.0)
    u = c - positive_part_rel(c - x, c, w)
    # where: c - (c - x) is not x bitwise; the bands join with matching value and slope.
    # Strict <: at |x| = c the saturated branch (slope 0) wins even when 1 - w rounds to 1
    # (vote HH2).
    return jnp.where(jnp.abs(x) < c * (1.0 - w), x, positive_part_rel(u + c, c, w) - c)


def _clamp01(f, w):
    """C1 clamp of ``f`` into [0, 1]: exact on [w, 1 - w], 0 below 0, 1 above 1 (votes J1, K3).
    The band is min(w, 0.5) so 0 and 1 stay exact at every accepted width (vote GG2)."""
    w = min(w, 0.5)
    return 1.0 - positive_part_rel(1.0 - positive_part_rel(f, 1.0, w), 1.0, w)


def _zu(x, w):
    """ZU = x + 2 Gvsec inside the calm window, else x (mo_sso_cosmo.f90:879-884)."""
    if w.dtype == jnp.bool_:
        return jnp.where(w, x + 2.0 * _GVSEC, x)
    return x + (2.0 * _GVSEC) * w


def _sqrt0(x):
    """sqrt(x) for x > 0, 0 otherwise, with no infinite derivative reaching x <= 0."""
    ok = x > 0.0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)


def _column(pf, ph, fi_in, fis, t, u, v, stdh, gamma, theta, sigma, latm, sfcf, dt, cfg, w,
            g, R_d, c_pd):
    """One column of ``sso`` (Fortran level j3 = python index j3 - 1)."""
    sw = _Sw(w)
    ke = pf.shape[0]
    J = jnp.arange(1, ke + 1)                      # Fortran full-level index
    dtype = pf.dtype
    gkdrag_add = jnp.maximum(0.0, cfg.gkdrag_enh - cfg.gkdrag)
    grcrit_add = jnp.maximum(0.0, cfg.grcrit_enh - cfg.grcrit)
    kdrag = cfg.gkdrag + gkdrag_add * latm
    rcrit = cfg.grcrit + grcrit_add * latm

    zfi = fi_in - fis
    lo_sso = stdh > cfg.minsso_m
    lo_gwd = stdh > jnp.maximum(cfg.minsso_m, cfg.minsso_gwd_m)
    stdh_div = jnp.where(lo_sso, stdh, 1.0)     # divisor: outputs are masked where not lo_sso

    # ---------------- sso_setup ----------------
    gamma = jnp.maximum(gamma, _GTSEC)
    mi3h0 = ke // 3
    zcons1 = 1.0 / R_d
    zcons2 = scaled_buoyancy(g, c_pd, gravity=g)  # ICON g²/cp before division by T
    hgt = zfi / g

    def search(zh):
        lo1 = hgt > zh
        nxt = jnp.concatenate([lo1[1:], jnp.zeros((1,), bool)])
        tog = (lo1 != nxt) & (J >= mi3h0)
        return jnp.min(jnp.where(tog, J, ke))

    kknu = jnp.minimum(search(4.0 * stdh), ke)
    kknu2 = search(3.0 * stdh)
    mknub = jnp.minimum(search(2.0 * stdh), ke)
    mknul = search(stdh)
    mknul = jnp.where(mknub == ke, ke, mknul)
    mknub = jnp.where(mknub == mknul, mknub - 1, mknub)
    mi3h = jnp.minimum(ke - 2, kknu)

    # half-level quantities at Fortran half levels 2..ke (python index 1..ke-1);
    # index 0 holds a finite placeholder that no consumer reads
    tm1 = jnp.concatenate([t[:1], t[:-1]])
    pfm1 = jnp.concatenate([pf[:1] - 1.0, pf[:-1]])
    zdp = pf - pfm1
    tsum = t + tm1
    dT = t - tm1
    ph_top = jnp.where(J == 1, ph[1], ph[:-1])      # finite placeholder when p_half[0] = 0
    prho_h = 2.0 * ph_top * zcons1 / tsum
    pstab_h = 2.0 * zcons2 / tsum * (1.0 - c_pd * prho_h * dT / zdp)
    pstab_h = sw.max(pstab_h, _GSSEC)
    zsqst = jnp.sqrt(pstab_h)

    # blocked flow: mean wind between 1 and 2 stdh (j3 = ke .. mi3h)
    dph = ph[1:] - ph[:-1]
    in_low = (J >= mknub) & (J <= mknul) & (J >= mi3h)

    def acc_low(c, x):
        on, tu, tv = x
        return (jnp.where(on, c[0] + tu, c[0]), jnp.where(on, c[1] + tv, c[1])), None

    (ulow, vlow), _ = jax.lax.scan(acc_low, (jnp.zeros((), dtype), jnp.zeros((), dtype)),
                                   (in_low, u * dph, v * dph), reverse=True)
    den = ph[mknul] - ph[mknub - 1]
    ulow = ulow / den
    vlow = vlow / den
    znorm = sw.max(_sqrt0(ulow * ulow + vlow * vlow), _GVSEC)
    pvph_ke1 = znorm

    zu = _zu(ulow, sw.window(ulow))
    psi_low = theta - _atan(vlow / zu)
    zb = 1.0 - _PB1 * gamma - _PB2 * (gamma * gamma)
    zc = _PC1 * gamma + _PC2 * (gamma * gamma)
    s_low, c_low = _sin(psi_low), _cos(psi_low)
    d1 = zb - (zb - zc) * (s_low * s_low)
    d2 = (zb - zc) * s_low * c_low
    dmod = jnp.sqrt(d1 * d1 + d2 * d2)

    zvt1 = ulow * u + vlow * v
    zvt2 = -(vlow * u) + ulow * v
    zvpf = (zvt1 * d1 + zvt2 * d2) / (znorm * dmod)
    zvpfm1 = jnp.concatenate([zvpf[:1], zvpf[:-1]])

    pvph_raw = ((ph[:-1] - pfm1) * zvpf + (pf - ph[:-1]) * zvpfm1) / zdp
    if sw.wf == 0:
        pvph_h = jnp.where(pvph_raw < _GVSEC, _GVSEC, pvph_raw)
    else:
        pvph_h = sw.max(pvph_raw, _GVSEC)
    crit_rng = (J >= 2) & (J < mknub)
    c_crit = sw.below(pvph_raw, _GVSEC, 1.0, sw.ws)
    if sw.ws == 0:
        kcrit = jnp.max(jnp.where(c_crit & crit_rng, J, 1))
        K_crit = J <= kcrit                              # "j3 <= kcrit"
    else:
        c_crit = jnp.where(crit_rng, c_crit, 0.0)
        # survival applied once (vote I1): at the first profile level (kknu2 - 1) the
        # product over every critical level at or below it, above it 1 - c_j; MIN(tau,
        # tau_below) carries the attenuation upward
        surv = jnp.cumprod((1.0 - c_crit)[::-1])[::-1]
        K_crit = 1.0 - jnp.where(J == kknu2 - 1, surv, 1.0 - c_crit)

    # Brunt-Vaisala frequency and density of the blocked layer (j3 = mi3h .. ke)
    in_stab = (J >= mknub + 1) & (J <= mknul) & (J >= mi3h)
    zst = zcons2 / t * (1.0 - c_pd * prho_h * dT / zdp)

    def acc_stab(c, x):
        on, a, b = x
        s = jnp.where(on, sw.max(c[0] + a, _GSSEC), c[0])
        r = jnp.where(on, c[1] + b, c[1])
        return (s, r), None

    (pstab_ke1, prho_ke1), _ = jax.lax.scan(
        acc_stab, (jnp.zeros((), dtype), jnp.zeros((), dtype)),
        (in_stab, zst * zdp, ph[:-1] * 2.0 * zdp * zcons1 / tsum))
    dpn = pf[mknul - 1] - pf[mknub - 1]
    pstab_ke1 = sw.max(pstab_ke1 / dpn, _GSSEC)
    prho_ke1 = prho_ke1 / dpn

    # mean-flow Richardson number on half levels 2..ke
    zdwind = sw.max(jnp.abs(zvpf - zvpfm1), _GVSEC)
    rr = zdp / (g * prho_h * zdwind)
    pri_h = sw.max(pstab_h * (rr * rr), rcrit)

    # envelope top kkenvh (cf. Lott-Miller eq. 4.8) and breaking top kkcrith
    zwind = (ulow * u + vlow * v) / sw.max(_sqrt0(ulow * ulow + vlow * vlow), _GVSEC)
    zwind = sw.max(jnp.abs(zwind), _GVSEC)
    nq = zsqst / prho_h
    nqp1 = jnp.concatenate([nq[1:], nq[-1:]])         # half level j3 + 1 (j3 <= ke-1)
    term = dph / g * ((nqp1 + nq) / 2.0) / zwind
    in_env = (J >= mi3h) & (J <= ke - 1) & (J >= kknu2)
    gfr = cfg.gfrcrit

    def acc_env(c, x):
        on, tr, j = x
        znu, kk = c
        new = jnp.where(on, znu + tr, znu)
        hit = on & (znu <= gfr) & (new > gfr) & (kk == ke)
        return (new, jnp.where(hit, j, kk)), new

    (_, kkenvh), znu = jax.lax.scan(acc_env, (jnp.zeros((), dtype), jnp.asarray(ke)),
                                    (in_env, term, J))
    if sw.wc == 0:
        m_env = J >= kkenvh                              # "j3 >= kkenvh"
        q_up = J < kkenvh
    else:
        m_env = jnp.where(J == ke, 1.0,
                          jnp.where(in_env, step_rel(znu - gfr, gfr, sw.wc), 0.0))
        q_up = 1.0 - m_env
        w_env = m_env - jnp.concatenate([jnp.zeros((1,), dtype), m_env[:-1]])

    in_crh = (J >= 2) & (J <= ke - 1)

    def acc_crh(c, x):
        on, q, tr, j = x
        znup, kk = c
        if q.dtype == jnp.bool_:
            on = on & q
            new = jnp.where(on, znup + tr, znup)
        else:
            new = jnp.where(on, znup + q * tr, znup)
        hit = on & (znup <= _FR_CRITH) & (new > _FR_CRITH) & (kk == ke)
        return (new, jnp.where(hit, j, kk)), new

    (_, kkcrith), znup = jax.lax.scan(acc_crh, (jnp.zeros((), dtype), jnp.asarray(ke)),
                                      (in_crh, q_up, term, J), reverse=True)
    kkcrith = jnp.minimum(kkcrith, kknu)

    # directional information and assumed SSO profile within the envelope layer
    psi = theta - _atan(v / _zu(u, sw.window(u)))
    zgvar = jnp.maximum(stdh * g, 1.0)
    zggeo = jnp.maximum(zfi, 1.0)
    zfim1 = jnp.concatenate([zfi[:1], zfi[:-1]])
    if sw.wc == 0:
        zggeenv = sw.max(1.0, (zfi[kkenvh - 1] + zfi[kkenvh - 2]) / 2.0)
        zblock = zfi[kkenvh - 1] / g
    else:
        zggeenv = sw.max(1.0, jnp.sum(w_env * ((zfi + zfim1) / 2.0)))
        zblock = jnp.sum(w_env * zfi) / g
    zarg = (zggeenv - zggeo) / (zggeo + zgvar)
    zzdep = _sqrt0(zarg) if sw.wp == 0 else sqrt_c1(zarg, sw.wp)

    # ---------------- gw_stress ----------------
    zeff = sw.pos(3.0 * stdh - zblock, 3.0 * stdh)
    zramp = jnp.maximum(0.0, jnp.minimum(1.0, (stdh - cfg.minsso_gwd_m)
                                         / jnp.maximum(_RAMP_MIN, cfg.minsso_gwd_m)))
    tau_ke1 = (kdrag * prho_ke1 * sigma * (zeff * zeff) * 0.5 / stdh_div * pvph_ke1 * dmod
               * jnp.sqrt(pstab_ke1) * zramp)
    tau_ke1 = jnp.where(lo_gwd, tau_ke1, 0.0)

    # ---------------- gw_profil ----------------
    zoro = sigma * dmod / (4.0 * jnp.maximum(stdh, 1.0))
    above = J >= kknu2

    def prof(below, x):
        ab, pr, ps, pv, ri, kc = x
        zn = kdrag * pr * jnp.sqrt(ps) * pv * zoro
        zdz2 = below / sw.max(zn, _GSSEC)
        zsqri = jnp.sqrt(ri)
        zalfa = _sqrt0(ps * zdz2) / pv
        dd = 1.0 + zalfa * zsqri
        zriw = ri * (1.0 - zalfa) / (dd * dd)
        zdel = 4.0 / zsqri / rcrit + 1.0 / (rcrit * rcrit) + 4.0 / rcrit
        zbb = 1.0 / rcrit + 2.0 / zsqri
        zalpha = 0.5 * (-zbb + jnp.sqrt(zdel))
        qq = pv * zalpha
        zdz2n = qq * qq / ps
        brk = sw.below(zriw, rcrit, rcrit, sw.wc)
        tau = _sel(brk, zn * zdz2n, zn * zdz2)
        tau = sw.min_below(tau, below)
        small = sw.below(below, _GTSEC, _GTSEC, sw.wc)
        if small.dtype == jnp.bool_ and kc.dtype == jnp.bool_:
            tau = jnp.where(small | kc, 0.0, tau)
        else:
            tau = (1.0 - small.astype(dtype)) * (1.0 - kc.astype(dtype)) * tau
        tau = jnp.where(ab, tau_ke1, tau)
        return tau, tau

    rng = slice(1, ke)                                   # j3 = 2 .. ke
    _, tau_mid = jax.lax.scan(prof, tau_ke1,
                              (above[rng], prho_h[rng], pstab_h[rng], pvph_h[rng], pri_h[rng],
                               K_crit[rng]), reverse=True)
    ptau = jnp.concatenate([jnp.zeros((1,), dtype), tau_mid, tau_ke1[None]])

    # linear decrease between kkenvh and kkcrith
    if sw.wc == 0:
        ztau2, ztau3 = ptau[kkenvh - 1], ptau[kkcrith - 1]
        ph_env, ph_crh = ph[kkenvh - 1], ph[kkcrith - 1]
        lin = (J > kkcrith) & (J < kkenvh)
    else:
        c_crh = jnp.where(in_crh, step_rel(znup - _FR_CRITH, _FR_CRITH, sw.wc), 0.0)
        anyc = c_crh[1]                                  # Fortran level 2
        G = jnp.where(J > kknu, 1.0, anyc - c_crh)       # P(crossing above j) (vote I2)
        G = jnp.where(J == 1, 0.0, G)                    # "j3 > kkcrith"
        w_crh = jnp.concatenate([G[1:], jnp.ones((1,), dtype)]) - G
        lin = G * (1.0 - m_env)
        ztau2, ztau3 = jnp.sum(w_env * ptau[:-1]), jnp.sum(w_crh * ptau[:-1])
        ph_env, ph_crh = jnp.sum(w_env * ph[:-1]), jnp.sum(w_crh * ph[:-1])
    zdelp = ph[:-1] - ph_env
    zdelpt = ph_crh - ph_env
    ok = zdelpt != 0.0                                   # empty interval when 0 (hard)
    if sw.wc == 0:
        tau_lin = ztau2 + (ztau3 - ztau2) * zdelp / jnp.where(ok, zdelpt, 1.0)
    else:   # soft endpoints: fraction kept in [0, 1], C1, exact on [w, 1 - w] (votes I3, J1)
        tau_lin = ztau2 + (ztau3 - ztau2) * _clamp01(zdelp / jnp.where(ok, zdelpt, 1.0), sw.wc)
    tau_lin = jnp.where(ok, tau_lin, ztau2)
    ptau = jnp.concatenate([_sel(lin, tau_lin, ptau[:-1]), ptau[-1:]])
    ptau = jnp.where(lo_gwd, ptau, 0.0)

    # ---------------- sso: tendencies ----------------
    ztemp = -(g * (ptau[1:] - ptau[:-1])) / (pvph_ke1 * dph)
    dud = (ulow * d1 - vlow * d2) * ztemp / dmod
    dvd = (vlow * d1 + ulow * d2) * ztemp / dmod
    top = J <= _N_CAPPED
    dud = jnp.where(top, sw.cap(dud), dud)
    dvd = jnp.where(top, sw.cap(dvd), dvd)
    fac_sfc = jnp.where(J == ke, sfcf, 1.0)
    zcs = _cos(psi)
    zcs = zcs * zcs
    zss = 1.0 - zcs
    zzd1 = zb * zcs + zc * zss
    zconb = dt * cfg.gkwake * sigma / (2.0 * stdh_div)
    zabsv = 0.5 * _sqrt0(u * u + v * v)
    zratio = (zcs + gamma * zss) / (gamma * zcs + zss)
    zbet = sw.pos(2.0 - 1.0 / zratio, 2.0) * zconb * zzdep * zzd1 * zabsv
    zbet = zbet * fac_sfc * jnp.minimum(1.0, cfg.blockred * stdh / (zfi / g))
    dub = -(u / dt * (zbet / (1.0 + zbet)))
    dvb = -(v / dt * (zbet / (1.0 + zbet)))
    dud = _sel(m_env, dub, dud)
    dvd = _sel(m_env, dvb, dvd)
    dud = jnp.where(lo_sso, dud, 0.0)
    dvd = jnp.where(lo_sso, dvd, 0.0)

    # surface stress: flux increments from the top
    zgdph = -(g / dph)

    def acc_flux(c, x):
        a, b, gd = x
        return (a / gd + c[0], b / gd + c[1]), None

    (ustr, vstr), _ = jax.lax.scan(acc_flux, (jnp.zeros((), dtype), jnp.zeros((), dtype)),
                                   (dud, dvd, zgdph))
    kenv_out = jnp.where(lo_sso, kkenvh, ke).astype(jnp.int32)
    return dud, dvd, ustr, vstr, kenv_out


def icon_sso_drag(p_full, p_half, geo_full, T, u, v, sso: SSOFields, *, geo_sfc, lat_mask,
                  sfcfric_fac, dt, cfg: IconSSOConfig = IconSSOConfig(), g=constants.g,
                  R_d=constants.R_d, c_pd=constants.c_pd) -> IconSSOOutput:
    """ICON ``sso`` on ``(ncol, nlev)`` columns (level 0 = top); see the module docstring.

    ``sso`` fields, ``geo_sfc``, ``lat_mask`` and ``sfcfric_fac`` are ``(ncol,)``.
    ``dt`` is ICON's ``tcall_sso`` [s].  ``g``, ``R_d``, ``c_pd`` default to
    ``legoesm.constants``; the oracle test passes ICON's mo_physical_constants."""
    ke = p_full.shape[-1]
    if ke < 6:
        raise ValueError(f"icon_sso_drag needs nlev >= 6 (ke/3 >= 2); got {ke}")
    w = icon_sso_widths(cfg)
    args = (p_full, p_half, geo_full, geo_sfc, T, u, v, sso.std, sso.gamma, sso.theta,
            sso.sigma, lat_mask, sfcfric_fac)
    tun = {k: getattr(cfg, k) for k in cfg._fields if k not in WIDTH_FIELDS}
    # one working dtype, JAX promotion over every number in the arithmetic: column inputs,
    # scalars and tunables (votes V1, T1, U1). Typed scalars (NumPy / JAX) are cast to it
    # before any coefficient is formed; Python numbers stay weak and untouched.
    dtype = jnp.result_type(*args, dt, g, R_d, c_pd, *tun.values())

    def cast(x):
        return x if type(x) in (int, float) else jnp.asarray(x, dtype)
    dt, g, R_d, c_pd = map(cast, (dt, g, R_d, c_pd))
    cfg = cfg._replace(**{k: cast(x) for k, x in tun.items()})

    def col(pf, ph, fi, fis, t, uu, vv, sd, ga, th, si, lm, sf):
        return _column(pf, ph, fi, fis, t, uu, vv, sd, ga, th, si, lm, sf, dt, cfg, w,
                       g, R_d, c_pd)

    out = jax.vmap(col)(*(jnp.asarray(a, dtype) for a in args))
    return IconSSOOutput(*out)
