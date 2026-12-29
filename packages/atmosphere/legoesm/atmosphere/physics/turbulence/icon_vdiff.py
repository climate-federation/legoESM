"""ICON release-2026.10-public TTE vertical diffusion and MPAS adapter.

The option implements only ICON's default TTE branch
(configure_model/mo_turb_vdiff_config.f90:147), and the 3D-Smagorinsky branch
(mo_turb_vdiff.f90:542, atm_exchange_coeff3d, diffuse_hori_velocity,
diffuse_vert_velocity, diffuse_scalar) is not selectable.

The column API follows the down, surface-coupling, and up stages of
mo_turb_vdiff.f90. Full profiles end at the surface and interior exchange
profiles omit both exterior interfaces. Leading dimensions are independent
columns. The caller supplies surface exchange and fluxes. Arrays returned by the
column calls are local work products.

ICON updates ocean z0 inside vdiff_up (Charnock + viscous); in legoESM the
repo surface code owns roughness (user decision 2026-12-20), so that update
is not applied.

The default smooths the traced limiters, Richardson/buoyancy branches, phase
selection, boundary-layer comparisons and ocean fraction test. See the oracle's
RULES.md for per-case gaps and input-domain limits. Isolated default gaps on the
synthetic fixtures reach 0.334 m in mixing length (relative limiters), 0.133
m²/s in km (Ri smoothing), 137 m²/s in kh (phase), 0.150 m in CBL height
(energy crossing), 837 m²/s in km (CBL height selection), and 0.617 mm in
ocean roughness (tile presence). The large closure gaps occur in deliberately
threshold-adjacent columns. ICON_VDIFF_HARD_LIMIT sets every width to zero.
Pass the config and other scheme selections as static arguments to JIT, or
close over them.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics._shared import louis_stability_functions
from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.atmosphere.physics.turbulence.pbl_height import diagnose_pbl_height
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    latent_enthalpy_correction, surface_moisture_flux,
)
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_graupel_constants
from legoesm.atmosphere.physics.microphysics.icon_switches import if_, tetens_vapor_pressure
from legoesm.core.profile_metrics import safe_sqrt
from legoesm.core.smooth import abs_tanh, max_rel, min_rel, positive_part_rel, stable_div, step_rel
from legoesm.thermo import poisson_power

__physics_contract__ = {
    "summary": "ICON TTE closure and split implicit vertical diffusion of wind, dry static energy and tracers.",
    "inputs": {
        "full/half heights": "m", "pressure": "Pa", "temperature": "K",
        "mass": "kg/m^2", "timestep": "s", "tte": "m^2/s^2",
        "surface flux": "variable dependent, downward positive except additional tracer emissions",
    },
    "outputs": {
        "wind tendency": "m/s^2", "heat convergence": "W/m^2 per layer",
        "humidity/tracer tendencies": "kg/kg/s", "kinetic energy dissipation": "W/m^2",
    },
    "sign_convention": "Top first. Surface flux into the surface is positive. Tracer emissions into air are positive.",
    "conserves": ["mass", "momentum", "energy"],
    "differentiable": True,
    "reference": "ICON 7de853356c, mo_turb_vdiff and mo_turb_vdiff_diag; Mauritsen et al. (2007).",
    "idealized_test": "tests/atmosphere/physics/turbulence/test_icon_vdiff.py",
}

__param_spec__ = {
    "IconVdiffConfig": {
        "scheme_key": "atm.turb.IconVdiffConfig",
        "params": {},
        "excluded": {
            "pr0": "TTE closure; training bounds pending standalone port review",
            "f_tau0": "TTE closure; training bounds pending standalone port review",
            "f_tau_limit_fraction": "TTE closure; training bounds pending standalone port review",
            "f_theta_limit_fraction": "TTE closure; training bounds pending standalone port review",
            "f_tau_decay": "TTE closure; training bounds pending standalone port review",
            "f_theta_decay": "TTE closure; training bounds pending standalone port review",
            "ek_ep_ratio_stable": "TTE closure; training bounds pending standalone port review",
            "ek_ep_ratio_unstable": "TTE closure; training bounds pending standalone port review",
            "c_f": "TTE mixing length; training bounds pending standalone port review",
            "c_n": "TTE mixing length; training bounds pending standalone port review",
            "wmc": "Surface momentum diagnostic; training bounds pending",
            "fbl": "TTE boundary layer closure; training bounds pending standalone port review",
            "lmix_max": "Mixing-length cap",
            "z0m_min": "Roughness floor",
            "z0m_oce": "Fallback ocean roughness",
            "limiter_rel_width": "RULE 5 limiter width",
            "ri_width": "RULE 5 Richardson and buoyancy width",
            "temperature_width_K": "RULE 5 phase-selection width",
            "cbl_energy_width": "RULE 5 boundary-layer dry static energy comparison width",
            "cbl_height_width_m": "RULE 5 boundary-layer height comparison width",
            "presence_width": "RULE 5 surface fraction presence width",
        },
    },
}

# mo_turb_vdiff_params.f90:23–46 (working-precision parameter folds).
_CKAP = constants.kappa_von_karman
_CCHAR = 0.018
_VISCOUS_COEFF = 0.11
_CB = _CC = 5.0
_EPS_SHEAR = 1.0e-5
_EPS_CORIO = 5.0e-5
_TTE_MIN = 1.0e-10
_NWP_TTE_INITIAL = 1.0e-4  # mo_nwp_vdiff_interface.f90:1428
_SURFACE_RI_WIND_SQ_MIN = 1.0  # mo_turb_vdiff_diag.f90:781,892–905
_CHNEU = 0.3
_SHN = 2.22 * 0.22 * math.sqrt(2.0)
_SMN = _SHN * 1.24 * 2.37 / 3.69
_DA1 = 1.0 / ((_SMN * _SMN) * _SMN)
_TPFAC1 = 1.5
_TPFAC2 = 1.0 / _TPFAC1
_TPFAC3 = 1.0 - _TPFAC2

# mo_turb_vdiff.f90:483, 2348, 2551 (diagnostic sentinel and roughness limits).
_SURFACE_MIXLEN = -999.0
_RELATIVE_WIND_MIN = 1.0
_VISCOUS_ROUGHNESS_CAP_M = 0.01
# mo_turb_vdiff_diag.f90:44 and mo_convect_tables.f90:83–94, 141–151, 217–265.
_THERMOSPHERE_HEIGHT_M = 100e3
_SPLINE_SCALE = 20.0
_SPLINE_STEP_K = 0.05
_SPLINE_LOW, _SPLINE_HIGH = 1000.0, 8000.0
_EXTENDED_SPLINE_HIGH = 3000.0 * _SPLINE_SCALE
_SPLINE_INSET = 1.0e-6
_FREEZING_KNOT = 5463
_AES_WATER = (-6096.9385, 21.2409642, -2.711193, 1.673952, 2.433502)
_AES_ICE = (-6024.5282, 29.32707, 1.0613868, -1.3198825, -0.49382577)
_AES_LINEAR_SCALE = 0.01
_AES_QUADRATIC_SCALE = 1.0e-5

# Reference namelist values (mo_nh_testcases_nml.f90:274–276, mo_sleve_nml.f90:95).
ICON_FIXED_UFRIC = 0.45
ICON_FIXED_SHFLX = 0.1
ICON_FIXED_LHFLX = 0.0
ICON_TOP_HEIGHT_M = 23500.0
# mo_physical_constants.f90:135,149,151 and mo_granules_phys.f90:22.
_RD_RV = constants.R_d_icon / constants.R_v
_RV_RD = constants.R_v / constants.R_d_icon
_VTMPC1 = _RV_RD - 1.0
_RD_CPD = constants.R_d_icon / constants.c_pd
_RGRAV = 1.0 / constants.g_icon
_TETENS = icon_aes_graupel_constants()
# Transcendental hooks share the existing ICON oracle's optional libm comparison.
_exp = jnp.exp
_log = jnp.log
_pow = jnp.power

# mo_turb_vdiff.f90:1237–1295, zero-based indices.
_U, _V, _QL, _QI, _QVAR, _TTE, _THVAR, _HEAT, _QV, _TRACERS = range(10)
_MWIND, _MTRACER, _MVAR, _MTTE, _MTHVAR, _MHEAT, _MQV = range(7)
_MATRIX_FOR_VAR = (_MWIND, _MWIND, _MTRACER, _MTRACER, _MVAR, _MTTE, _MTHVAR, _MHEAT, _MQV)
_LOWER, _DIAG, _UPPER = range(3)


class IconVdiffConfig(NamedTuple):
    """ICON namelist defaults (mo_turb_vdiff_config.f90:128–189) and RULE 5 widths."""

    pr0: float = 1.0
    f_tau0: float = 0.17
    f_tau_limit_fraction: float = 0.25
    f_theta_limit_fraction: float = 0.0
    f_tau_decay: float = 4.0
    f_theta_decay: float = 4.0
    ek_ep_ratio_stable: float = 3.0
    ek_ep_ratio_unstable: float = 2.0
    c_f: float = 0.185
    c_n: float = 2.0
    wmc: float = 0.5
    fbl: float = 3.0
    lmix_max: float = 150.0
    z0m_min: float = 1.5e-5
    z0m_oce: float = 1e-3

    limiter_rel_width: float = 0.01
    ri_width: float = 0.01
    temperature_width_K: float = 0.1
    cbl_energy_width: float = 1.0
    cbl_height_width_m: float = 1.0
    presence_width: float = 1.0e-9

    @property
    def f_theta0(self):
        return -jnp.sqrt(self.f_tau0**2 / 2.0 / self.pr0)

    @property
    def c_e(self):
        return jnp.sqrt(self.f_tau0**3)


ICON_VDIFF_HARD_LIMIT = IconVdiffConfig(
    limiter_rel_width=0.0, ri_width=0.0, temperature_width_K=0.0,
    cbl_energy_width=0.0, cbl_height_width_m=0.0, presence_width=0.0,
)


class IconVdiffLaneConfig(NamedTuple):
    """Host surface exchange and standalone ICON closure settings."""

    kernel: IconVdiffConfig = IconVdiffConfig()
    surface: SurfaceLayerConfig = SurfaceLayerConfig()


ICON_VDIFF_CHECKPOINT_KEY = "physstate_icon_vdiff_state"


def check_icon_vdiff_carry(carry, ncol, nlev):
    shape = (ncol, 2, nlev)
    if (getattr(carry, "shape", None) != shape
            or not jnp.issubdtype(carry.dtype, jnp.floating)):
        raise ValueError(f"icon_vdiff requires PhysicsState.icon_vdiff_state with "
                         f"floating dtype and shape {shape}, got "
                         f"{getattr(carry, 'shape', None)}")


def init_icon_vdiff_state(ncol, nlev, dtype):
    """NWP cold start, mo_nwp_vdiff_interface.f90:1427–1428."""
    return jnp.stack((
        jnp.full((ncol, nlev), _NWP_TTE_INITIAL, dtype=dtype),
        jnp.zeros((ncol, nlev), dtype=dtype),
    ), axis=1)


class IconVdiffColumn(NamedTuple):
    """Input profiles, top first. Tracers carry a final species axis."""

    z_full: jax.Array
    z_half: jax.Array
    geopotential: jax.Array
    mass: jax.Array
    pressure: jax.Array
    pressure_half: jax.Array
    u: jax.Array
    v: jax.Array
    temperature: jax.Array
    virtual_temperature: jax.Array
    qv: jax.Array
    condensate: jax.Array
    cloud_fraction: jax.Array
    ql: jax.Array
    qi: jax.Array
    qvar: jax.Array
    tracers: jax.Array
    tracer_emissions: jax.Array
    tte: jax.Array
    thvar: jax.Array
    coriolis: jax.Array
    ustar: jax.Array


class IconVdiffSurface(NamedTuple):
    """Surface-exchange inputs. factor is the unscaled output of sfc_exchange_coeff."""

    factor: jax.Array
    km: jax.Array
    kv: jax.Array
    kte: jax.Array
    kth: jax.Array
    tte: jax.Array
    thvar: jax.Array | None  # None uses the lowest interior intermediate variance
    ri: jax.Array
    kh_tile: jax.Array
    tte_fixed: jax.Array


class IconVdiffExchange(NamedTuple):
    """Column closure outputs, with nlev-1 entries in interior profiles."""

    heat: jax.Array
    cbl_height: jax.Array
    thvar: jax.Array
    tte: jax.Array
    km: jax.Array
    kh: jax.Array
    kv: jax.Array
    kte: jax.Array
    kth: jax.Array
    factor: jax.Array
    theta_bottom: jax.Array
    thetav_bottom: jax.Array
    thetal_bottom: jax.Array
    qsat_bottom: jax.Array
    latent_heat_bottom: jax.Array
    ri: jax.Array
    mixlen: jax.Array


class IconVdiffDown(NamedTuple):
    exchange: IconVdiffExchange
    factor_surface: jax.Array
    ri: jax.Array
    mixlen: jax.Array
    tte: jax.Array
    thvar: jax.Array
    matrix: jax.Array
    matrix_bottom: jax.Array
    rhs: jax.Array
    rhs_bottom: jax.Array


class IconVdiffTendencies(NamedTuple):
    u: jax.Array
    v: jax.Array
    heat: jax.Array
    qv: jax.Array
    ql: jax.Array
    qi: jax.Array
    tracers: jax.Array
    qvar: jax.Array
    tte: jax.Array
    thvar: jax.Array
    kinetic_dissipation: jax.Array
    roughness: jax.Array
    roughness_tile: jax.Array


def _step(x, width):
    return step_rel(x, 1.0, width) if width else x > 0.0


def _blend_at_zero(x, width):
    return _step(x + 0.5 * width, width)


def _aes_knot(index):
    ice = index < _FREEZING_KNOT
    t = _SPLINE_STEP_K * (index + ice.astype(index.dtype))
    a, b, c, d, e = (jnp.where(ice, ci, cw) for ci, cw in zip(_AES_ICE, _AES_WATER))
    es = _exp(a / t + b + c * _AES_LINEAR_SCALE * t
              + d * t * t * _AES_QUADRATIC_SCALE + e * _log(t))
    derivative = -a / (t * t) + c * _AES_LINEAR_SCALE + d * t * (2.0 * _AES_QUADRATIC_SCALE) + e / t
    return (es * constants.R_d_icon / constants.R_v,
            _SPLINE_STEP_K * derivative * es * constants.R_d_icon / constants.R_v)


def _aes_saturation(t, warm, top_height, temperature_width=0.0):
    """CPU ICON Hermite lookup, evaluating the two table knots on demand."""
    scaled = _SPLINE_SCALE * t
    if top_height >= _THERMOSPHERE_HEIGHT_M:
        in_extension = scaled < _EXTENDED_SPLINE_HIGH
        limit = _SPLINE_HIGH - _SPLINE_INSET
        if temperature_width:
            capped = min_rel(scaled, limit, temperature_width * _SPLINE_SCALE / _SPLINE_HIGH)
        else:
            capped = jnp.where(scaled >= _SPLINE_HIGH, limit, scaled)
        scaled = jnp.where(in_extension, capped, scaled)
    x = scaled - jnp.trunc(scaled)
    index = jnp.trunc(scaled - jnp.where(warm, 0.0, 1.0))
    value, slope = _aes_knot(index)
    next_value, next_slope = _aes_knot(index + 1.0)
    dx = next_value - value
    ddx = next_slope + slope
    a = ddx - 2.0 * dx
    b = 3.0 * dx - ddx - slope
    # Invalid temperatures have no table value. ICON aborts the lookup.
    return jnp.where(
        (scaled > _SPLINE_LOW) & (scaled < _SPLINE_HIGH),
        value + x * (slope + x * (b + x * a)), jnp.nan,
    )


def _saturation_and_latent_heat(t, p, inv_p, cfg, iaes, top_height):
    temperature_offset = t - constants.T_freeze
    warm = temperature_offset >= 0.0
    phase = _blend_at_zero(temperature_offset, cfg.temperature_width_K)
    if cfg.temperature_width_K == 0:
        phase = warm
    latent_heat = if_(phase, constants.L_v_icon, constants.L_s_icon)
    if iaes:
        if cfg.temperature_width_K == 0:
            ua = _aes_saturation(t, warm, top_height)
        else:
            ua = if_(phase, _aes_saturation(t, True, top_height, cfg.temperature_width_K),
                     _aes_saturation(t, False, top_height, cfg.temperature_width_K))
        es = min_rel(ua * inv_p, 0.5, cfg.limiter_rel_width)
        qsat = es / (1.0 - _VTMPC1 * es)
    else:
        water = tetens_vapor_pressure(_exp, _TETENS["c1es"], _TETENS["c3les"],
                                      _TETENS["c4les"], constants.T_freeze, t)
        ice = tetens_vapor_pressure(_exp, _TETENS["c1es"], _TETENS["c3ies"],
                                    _TETENS["c4ies"], constants.T_freeze, t)
        es = if_(phase, water, ice)
        qsat = _RD_RV * es / (p - (1.0 - _RD_RV) * es)
    return qsat, latent_heat


def _cbl_height(ghf, heat, dynamic_height, cfg):
    """Dry CBL crossing and dynamic veto (mo_turb_vdiff_diag.f90:387–435)."""
    delta = heat[..., :-1] - heat[..., -1:]
    if cfg.cbl_energy_width == 0 and cfg.cbl_height_width_m == 0:
        index = jnp.max(jnp.where(delta > 0, jnp.arange(delta.shape[-1]), -1), axis=-1)
        valid = index >= 0
        level = jnp.maximum(index, 0)[..., None]

        def pick(x, shift=0):
            return jnp.take_along_axis(x, level + shift, axis=-1)[..., 0]

        z = pick(ghf)
        h = pick(heat)
        dh = jnp.where(valid, h - pick(heat, 1), 1.0)
        height = z - (z - pick(ghf, 1)) / dh * (h - heat[..., -1])
        veto = (delta[..., -1] > 0.0) & (z < dynamic_height)
        return jnp.where(valid & ~veto, height, 0.0)

    # Interior crossing candidates telescope from the bottom up. A local
    # positive crossing uses the two bracketing levels; no crossing gives 0 m.
    positive = _step(delta, cfg.cbl_energy_width)
    veto_at_bottom = positive[..., -1:]
    veto = veto_at_bottom * _step(dynamic_height[..., None] - ghf[..., :-1], cfg.cbl_height_width_m)
    upper_energy = positive_part_rel(delta, 1.0, cfg.cbl_energy_width)
    lower_energy = positive_part_rel(
        heat[..., -1:] - heat[..., 1:], 1.0, cfg.cbl_energy_width,
    )
    den = upper_energy + lower_energy
    upper_weight = stable_div(lower_energy, jnp.where(den > 0, den, 1.0))
    heights = ghf[..., 1:] + (ghf[..., :-1] - ghf[..., 1:]) * upper_weight
    heights = (1.0 - veto) * heights

    def take_crossing(height, inputs):
        weight, candidate = inputs
        return if_(weight, candidate, height), None

    return jax.lax.scan(
        take_crossing, jnp.zeros_like(dynamic_height),
        (jnp.moveaxis(positive, -1, 0), jnp.moveaxis(heights, -1, 0)),
    )[0]


def _kinetic_partition(tte, ri, cfg):
    if cfg.ri_width == 0:
        is_stable = ri > 0.0
        denominator = jnp.where(is_stable, cfg.pr0 + cfg.ek_ep_ratio_stable * ri,
                                cfg.ek_ep_ratio_unstable * ri - cfg.pr0)
        kinetic = tte / (1.0 + ri / denominator)
        return kinetic, kinetic * ri / denominator
    ri_abs = abs_tanh(ri, cfg.ri_width)
    ratio = if_(_blend_at_zero(ri, cfg.ri_width),
                ri_abs / (cfg.pr0 + cfg.ek_ep_ratio_stable * ri_abs),
                ri_abs / (cfg.pr0 + cfg.ek_ep_ratio_unstable * ri_abs))
    kinetic = tte / (1.0 + ratio)
    return kinetic, kinetic * ratio


def atm_exchange_coeff(column, ghf, ghh, dt, cfg=IconVdiffConfig(), *,
                       ufric, top_height, iaes=False, isrfc_type=0,
                       angular_velocity=constants.Omega_icon):
    """Interior TTE closure and near-surface thermodynamic diagnostics.

    Pass None for ufric outside prescribed-flux mode or top_height outside AES.
    """
    if column.temperature.shape[-1] < 3:
        raise ValueError("ICON vertical diffusion requires nlev >= 3")
    if isrfc_type == 1 and ufric is None:
        raise ValueError("ufric is required when isrfc_type == 1")
    if iaes and top_height is None:
        raise ValueError("top_height is required for AES forcing")
    t, p, q, x = column.temperature, column.pressure, column.qv, column.condensate
    inv_p = 1.0 / p
    theta = t * _pow(constants.p0ref_icon * inv_p, _RD_CPD)
    thetav = theta * (1.0 + _VTMPC1 * q - x)
    heat = column.geopotential + t * constants.c_pd
    qsat, lh = _saturation_and_latent_heat(t, p, inv_p, cfg, iaes, top_height)
    thetal = theta - lh / constants.c_pd * theta / t * x

    dz = ghf[..., :-1] - ghf[..., 1:]
    p_half = column.pressure_half[..., 1:-1]
    inv_dp = 1.0 / (p[..., :-1] - p[..., 1:])
    wt1 = (p_half - p[..., 1:]) * inv_dp
    wt2 = (p[..., :-1] - p_half) * inv_dp

    def mid(a):
        return wt1 * a[..., :-1] + wt2 * a[..., 1:]

    tm, tvm, thm, thvm = mid(t), mid(column.virtual_temperature), mid(theta), mid(thetav)
    qsm, lhm, xm, qm = mid(qsat), mid(lh), mid(x), mid(q)
    cloud = column.cloud_fraction
    clouds = cloud[..., :-1] * wt1 + cloud[..., 1:] * wt2
    factor = p_half / (tvm * constants.R_d_icon * dz)

    coriolis = max_rel(jnp.abs(column.coriolis), _EPS_CORIO, cfg.limiter_rel_width)
    ustar = ufric if isrfc_type == 1 else column.ustar
    dynamic_height = min_rel(ghf[..., 0], _CHNEU * ustar / coriolis, cfg.limiter_rel_width)
    cbl_height = _cbl_height(ghf, heat, dynamic_height, cfg)
    qtotal = q + x

    fux = lhm / (constants.c_pd * tm)
    fox = lhm / (constants.R_d_icon * tm)
    m1 = 1.0 + _VTMPC1 * (xm + qm)
    m2 = fux * m1 - _RV_RD
    m3 = _RD_RV * fox * qsm / (1.0 + _RD_RV * fux * fox * qsm)
    m5 = m1 - m2 * m3
    m4 = fux * m5 - 1.0
    dry_cloud_a = clouds * m5 + (1.0 - clouds) * m1
    dry_cloud_d = clouds * m4 + (1.0 - clouds) * _VTMPC1
    grad_thetal = (thetal[..., :-1] - thetal[..., 1:]) / dz
    grad_thetav = (thetav[..., :-1] - thetav[..., 1:]) / dz
    grad_q = (qtotal[..., :-1] - qtotal[..., 1:]) / dz
    buoy = (grad_thetal * dry_cloud_a + thm * dry_cloud_d * grad_q) * constants.g_icon / thvm
    shear = ((column.u[..., :-1] - column.u[..., 1:])**2
             + (column.v[..., :-1] - column.v[..., 1:])**2) / dz**2
    shear_scale = max_rel(shear, _EPS_SHEAR, cfg.limiter_rel_width)
    ri = buoy / shear_scale

    ri_pos = positive_part_rel(ri, 1.0, cfg.ri_width)
    f_tau = cfg.f_tau0 * (cfg.f_tau_limit_fraction
                         + (1.0 - cfg.f_tau_limit_fraction) / (1.0 + cfg.f_tau_decay * ri_pos))
    f_theta = cfg.f_theta0 * (cfg.f_theta_limit_fraction
                             + (1.0 - cfg.f_theta_limit_fraction) / (1.0 + cfg.f_theta_decay * ri_pos))
    if cfg.ri_width == 0:
        f_tau = jnp.where(ri > 0.0, f_tau, cfg.f_tau0)
        f_theta = jnp.where(ri > 0.0, f_theta, cfg.f_theta0)

    tte_old = column.tte[..., :-1]
    e_kin, e_pot = _kinetic_partition(tte_old, ri, cfg)
    sq_tau_ekin = jnp.sqrt(f_tau * e_kin)
    z_mid = ghh[..., 1:-1]
    inv_neutral = 1.0 / (_CKAP * z_mid) + 2.0 * angular_velocity / (cfg.c_f * sq_tau_ekin)
    root_buoy = safe_sqrt(jnp.maximum(0.0, buoy))
    if cfg.ri_width:
        root_buoy = root_buoy * _step(ri, cfg.ri_width)
    lmix = min_rel(cfg.lmix_max, 1.0 / (inv_neutral + root_buoy / (cfg.c_n * sq_tau_ekin)),
                   cfg.limiter_rel_width)

    abs_buoy = jnp.abs(buoy) if cfg.ri_width == 0 else buoy * jnp.tanh(ri / cfg.ri_width)
    g_over_theta = constants.g_icon / thvm
    root_tte = jnp.sqrt(tte_old)
    km = f_tau**2 * e_kin**2 / (
        cfg.c_e * e_kin * root_tte / lmix
        - g_over_theta * f_theta * safe_sqrt(e_kin * 2.0 * e_pot * abs_buoy / g_over_theta**2)
    )
    kh = 2.0 * f_theta**2 * e_kin * lmix / (cfg.c_e * root_tte)

    cbl = cbl_height[..., None]
    cbl_lower = 0.5 * cbl - ghf[..., :-1]
    cbl_upper = cbl - ghf[..., :-1]
    if cfg.cbl_height_width_m == 0:
        lower, upper = cbl_lower >= 0.0, cbl_upper >= 0.0
        depth = jnp.where(upper, cbl - z_mid, 1.0)
        lmc = 1.0 / (inv_neutral + cfg.fbl / (_CKAP * depth))
    else:
        present = _step(cbl, cfg.cbl_height_width_m)
        lower = present * (1.0 - _step(-cbl_lower, cfg.cbl_height_width_m))
        upper = present * (1.0 - _step(-cbl_upper, cfg.cbl_height_width_m))
        depth = positive_part_rel(cbl - z_mid, 1.0, cfg.cbl_height_width_m)
        scaled_depth = _CKAP * depth
        lmc = scaled_depth / (inv_neutral * scaled_depth + cfg.fbl)
    km_cbl = cfg.f_tau0**2 / cfg.c_e * lmc * jnp.sqrt(e_kin)
    km_upper = max_rel(km, km_cbl, cfg.limiter_rel_width)
    kh_upper = max_rel(kh, km_upper / cfg.pr0, cfg.limiter_rel_width)
    km = if_(lower, km_cbl, if_(upper, km_upper, km))
    kh = if_(lower, km_cbl / cfg.pr0, if_(upper, kh_upper, kh))

    louis_m, louis_h = louis_stability_functions(
        ri, lmix, dz, _CB, _CC, None, None, z_full_pair=(ghf[..., :-1], ghf[..., 1:]),
        operation_order="icon_vdiff", ri_abs=abs_tanh(ri, cfg.ri_width) if cfg.ri_width else None,
        power=_pow,
    )
    unstable = _step(-ri, cfg.ri_width)
    km, kh = if_(unstable, km * louis_m, km), if_(unstable, kh * louis_h, kh)
    production = km * shear
    production = if_(_step(ri, cfg.ri_width), production, production - 2.0 * kh * buoy)
    dissipation_len = lmix / (cfg.c_e * dt)
    ktest = 1.0 + (production * dt / root_tte + root_tte * 2.0) / dissipation_len
    # (sqrt(k) - 1)**2 has zero slope at k=1, so the hard max gives a C1
    # composite. Keep this max hard.
    increment = jnp.sqrt(jnp.maximum(ktest, 1.0)) - 1.0
    tte = max_rel(_TTE_MIN, (dissipation_len * increment)**2, cfg.limiter_rel_width)
    if cfg.limiter_rel_width == 0:
        tte = jnp.where(ktest <= 1.0, _TTE_MIN, tte)
    variance_old = column.thvar[..., :-1]
    variance = variance_old + (2.0 * kh * grad_thetav**2
                               - variance_old * jnp.sqrt(max_rel(_TTE_MIN, tte_old, cfg.limiter_rel_width))
                               / (_DA1 * lmix)) * dt
    variance = max_rel(_TTE_MIN, variance, cfg.limiter_rel_width)
    return IconVdiffExchange(
        heat, cbl_height, variance, tte, km, kh, kh * 0.5, km, kh, factor,
        theta[..., -1], thetav[..., -1], thetal[..., -1], qsat[..., -1], lh[..., -1], ri, lmix,
    )


def vdiff_surface_flux(dt, factor, exchange, pen, pfn, surface_value):
    """Downward flux of a mixed-time quantity (mo_turb_vdiff.f90:757)."""
    return factor / (_TPFAC1 * dt) * exchange * ((pen - 1.0) * surface_value + pfn)


def vdiff_mixed_time_value(new, old):
    """Compute the ICON over-implicit mixed-time value."""
    return _TPFAC1 * new + (1.0 - _TPFAC1) * old


def vdiff_new_time_value(mixed, old, *, scaled=False):
    """Recover the new time value. A scaled input has already been divided by tpfac1."""
    if scaled:
        return mixed + _TPFAC3 * old
    return mixed / _TPFAC1 + _TPFAC3 * old


def vdiff_get_richtmyer_coeff_momentum(matrix, rhs, factor_surface, km_tile, mass):
    """Compute tile momentum coupling coefficients from the downward sweep."""
    lower = matrix[..., -1, _LOWER, _MWIND, None]
    upper = matrix[..., -2, _UPPER, _MWIND, None]
    a3 = -km_tile * factor_surface[..., None] / mass[..., -1:]
    a2 = 1.0 - lower - a3
    a2sub = a2 - lower * upper
    bu = (rhs[..., -1, _U, None] - lower * rhs[..., -2, _U, None]) / a2sub
    bv = (rhs[..., -1, _V, None] - lower * rhs[..., -2, _V, None]) / a2sub
    return -a3 / a2sub, bu * _TPFAC1, bv * _TPFAC1


def vdiff_update_boundary(dt, mass_bottom, shflx, qflx, matrix, matrix_bottom,
                          heat_bottom, qv_bottom, rhs, *, uflx=None, vflx=None):
    """Set the bottom-row solution from downward mixed-time surface fluxes."""
    lower = matrix_bottom[..., _LOWER, 0, :]
    upper = matrix[..., -2, _UPPER, _MHEAT:]
    bottom = jnp.stack((heat_bottom, qv_bottom), axis=-1) / _TPFAC1
    flux = jnp.stack((shflx, qflx), axis=-1)
    bottom = bottom - dt * flux / mass_bottom[..., None]
    bottom = (bottom - lower * rhs[..., -2, _HEAT:_QV + 1]) / (1.0 - lower - lower * upper)
    lower = matrix[..., -1, _LOWER, _MWIND]
    upper = matrix[..., -2, _UPPER, _MWIND]
    momentum = []
    for index, flux in ((_U, uflx), (_V, vflx)):
        value = rhs[..., -1, index]
        if flux is None:
            diagonal = matrix[..., -1, _DIAG, _MWIND]
        else:
            value = value - dt * flux / mass_bottom
            diagonal = 1.0 - lower
        value = (value - lower * rhs[..., -2, index]) / (diagonal - lower * upper)
        momentum.append(value)
    bottom = jnp.concatenate((jnp.stack(momentum, axis=-1), rhs[..., -1, _QL:_HEAT],
                              bottom, rhs[..., -1, _TRACERS:]), axis=-1)
    return jnp.concatenate((rhs[..., :-1, :], bottom[..., None, :]), axis=-2)


def vdiff_get_tke(tte, ri, cfg=IconVdiffConfig()):
    """Diagnose kinetic energy on half levels, with zero at the model top."""
    kinetic, _ = _kinetic_partition(tte, ri, cfg)
    return jnp.concatenate((jnp.zeros_like(kinetic[..., :1]), kinetic), axis=-1)


def _append_level(x, bottom):
    return jnp.concatenate((x, bottom[..., None]), axis=-1)


def _zero_level(x):
    return _append_level(x, jnp.zeros_like(x[..., 0]))


def _matrix_rows(exchange, inv_mass):
    previous = jnp.concatenate((jnp.zeros_like(exchange[..., :1]), exchange[..., :-1]), axis=-1)
    lower = -previous * inv_mass
    upper = -exchange * inv_mass
    return jnp.stack((lower, 1.0 - lower - upper, upper), axis=-1)


def matrix_setup_elim(km, kh, kh_tile, kv, kte, kth, factor, inv_mass, inv_mass_half, *,
                      isrfc_type=0):
    """ICON's seven matrices and per-tile heat/humidity bottom rows.

    Matrix axes are (..., level, lower/diagonal/upper, matrix index).
    The reserved bottom slots for heat, qv, TTE and theta-v variance are zero.
    """
    if inv_mass.shape[-1] < 3:
        raise ValueError("ICON vertical diffusion requires nlev >= 3")
    kh_scaled = factor[..., :-1] * kh
    wind = _matrix_rows(factor * km, inv_mass)
    tracer = _matrix_rows(_zero_level(kh_scaled), inv_mass)
    variance = _matrix_rows(factor * kv, inv_mass)

    def half_rows(coeff):
        scaled = factor * coeff
        mapped = 0.5 * (scaled[..., :-1] + scaled[..., 1:])
        rows = _matrix_rows(mapped, inv_mass_half)
        return jnp.concatenate((rows, jnp.zeros_like(rows[..., :1, :])), axis=-2)

    heat = jnp.concatenate((_matrix_rows(kh_scaled, inv_mass[..., :-1]),
                            jnp.zeros_like(tracer[..., -1:, :])), axis=-2)
    matrix = jnp.stack((wind, tracer, variance, half_rows(kte), half_rows(kth), heat, heat), axis=-1)

    lower = jnp.broadcast_to(-kh_scaled[..., -1:] * inv_mass[..., -1:], kh_tile.shape)
    upper = -kh_tile * factor[..., -1:] * inv_mass[..., -1:]
    diag = 1.0 - lower if isrfc_type == 1 else 1.0 - lower - upper
    row = jnp.stack((lower, diag, upper), axis=-2)
    bottom = jnp.stack((row, row), axis=-1)

    # ICON stores the pivot before division. Leave the last solved row of
    # each matrix for the final RHS stage, and preserve reserved rows.
    top = matrix[..., 0, :, :]
    top_upper = top[..., _UPPER, :] / top[..., _DIAG, :]
    top = jnp.stack((top[..., _LOWER, :], top[..., _DIAG, :], top_upper), axis=-2)
    rows = jnp.moveaxis(matrix[..., 1:, :, :], -3, 0)
    nlev = matrix.shape[-3]
    truncated = jnp.asarray((False, False, False, True, True, False, False))

    def eliminate(previous_upper, inputs):
        k, row = inputs
        active = k < nlev - 1 - truncated
        pivot = row[..., _DIAG, :] - row[..., _LOWER, :] * previous_upper
        upper = row[..., _UPPER, :] / jnp.where(active, pivot, 1.0)
        pivot = jnp.where(active, pivot, row[..., _DIAG, :])
        upper = jnp.where(active, upper, row[..., _UPPER, :])
        return upper, jnp.stack((row[..., _LOWER, :], pivot, upper), axis=-2)

    _, rows = jax.lax.scan(eliminate, top_upper, (jnp.arange(1, nlev), rows))
    matrix = jnp.concatenate((top[..., None, :, :], jnp.moveaxis(rows, 0, -3)), axis=-3)
    return matrix, bottom


def rhs_setup(column, heat, tte, thvar, matrix, inv_mass, dt, ntiles):
    """Assemble the ICON RHS, including tracer emissions and turbulence boundaries."""
    tte_rhs = _append_level(tte[..., :-2], tte[..., -2] - matrix[..., -2, _UPPER, _MTTE] * tte[..., -1])
    thv_rhs = _append_level(thvar[..., :-2], thvar[..., -2] - matrix[..., -2, _UPPER, _MTHVAR] * thvar[..., -1])
    profiles = jnp.stack(
        (column.u, column.v, column.ql, column.qi, column.qvar, _zero_level(tte_rhs),
         _zero_level(thv_rhs), _zero_level(heat[..., :-1]), _zero_level(column.qv[..., :-1])),
        axis=-1,
    )
    tracers = _TPFAC2 * column.tracers
    emission = column.tracer_emissions * (inv_mass[..., -1:] * dt)
    tracers = jnp.concatenate((tracers[..., :-1, :], tracers[..., -1:, :] + emission[..., None, :]), axis=-2)
    rhs = jnp.concatenate((_TPFAC2 * profiles, tracers), axis=-1)
    bottom = _TPFAC2 * jnp.stack((heat[..., -1], column.qv[..., -1]), axis=-1)
    return rhs, jnp.broadcast_to(bottom[..., None, :], bottom.shape[:-1] + (ntiles, 2))


def _rhs_matrices(matrix, nvar):
    matrix_indices = _MATRIX_FOR_VAR + (_MTRACER,) * (nvar - _TRACERS)
    return jnp.take(matrix, jnp.asarray(matrix_indices), axis=-1)


def rhs_elim(matrix, rhs):
    """Forward eliminate each RHS and solve uncoupled bottom rows."""
    nlev, nvar = rhs.shape[-2:]
    rows = _rhs_matrices(matrix, nvar)
    top = rhs[..., 0, :] / rows[..., 0, _DIAG, :]
    k_levels = jnp.arange(1, nlev)
    var = jnp.arange(nvar)
    half_levels = (var == _TTE) | (var == _THVAR)
    last = nlev - 1 - half_levels
    deferred = (var == _U) | (var == _V) | (var == _HEAT) | (var == _QV)
    previous_upper = jnp.moveaxis(rows[..., :-1, _UPPER, :], -2, 0)

    def eliminate(previous, inputs):
        k, row, value, upper = inputs
        final = (k == last) & ~deferred
        active = (k < last) | final
        lower, pivot = row[..., _LOWER, :], row[..., _DIAG, :]
        numerator = value - jnp.where(final, lower * previous, previous * lower)
        pivot = jnp.where(final, pivot - lower * upper, pivot)
        value = jnp.where(active, numerator / jnp.where(active, pivot, 1.0), value)
        return value, value

    _, rest = jax.lax.scan(
        eliminate, top,
        (k_levels, jnp.moveaxis(rows[..., 1:, :, :], -3, 0),
         jnp.moveaxis(rhs[..., 1:, :], -2, 0), previous_upper),
    )
    bottom = jnp.concatenate((rest[-1, ..., :_THVAR], rest[-2, ..., _THVAR:_THVAR + 1],
                              rest[-1, ..., _THVAR + 1:]), axis=-1)
    return jnp.concatenate((top[..., None, :], jnp.moveaxis(rest[:-1], 0, -2),
                            bottom[..., None, :]), axis=-2)


def matrix_to_richtmyer_coeff(matrix, rhs, dt, delz, matrix_bottom, rhs_bottom, *,
                             shflx, lhflx, isrfc_type=0, idx_land=None, pcair=None, pcsat=None):
    """Bottom elimination and Richtmyer E/F for heat and humidity.

    Supply idx_land, pcair and pcsat together for ICON's JSBACH branch.
    Pass None for shflx and lhflx outside prescribed-flux mode.
    Returns E, F, updated tile matrix rows, and updated tile RHS.
    """
    if isrfc_type == 1 and (shflx is None or lhflx is None):
        raise ValueError("shflx and lhflx are required when isrfc_type == 1")
    lower = matrix_bottom[..., _LOWER, :, :]
    diag = matrix_bottom[..., _DIAG, :, :]
    upper = matrix_bottom[..., _UPPER, :, :]
    if idx_land is not None:
        al = lower[..., idx_land, 1]
        au = upper[..., idx_land, 1]
        land = jnp.arange(diag.shape[-2]) == idx_land
        humidity_diag = jnp.where(land, (1.0 - al - pcair * au)[..., None], diag[..., 1])
        humidity_upper = jnp.where(land, (pcsat * au)[..., None], upper[..., 1])
        diag = jnp.stack((diag[..., 0], humidity_diag), axis=-1)
        upper = jnp.stack((upper[..., 0], humidity_upper), axis=-1)
    diag = diag - lower * matrix[..., -2, _UPPER, None, _MHEAT:]
    if isrfc_type == 1:
        prescribed = jnp.stack((-shflx * constants.c_pd * dt / delz, -lhflx * dt / delz), axis=-1)
        upper = prescribed[..., None, :]
    upper = upper / diag
    rhs_bottom = (rhs_bottom - lower * rhs[..., -2, None, _HEAT:_QV + 1]) / diag
    return -upper, rhs_bottom * _TPFAC1, jnp.stack((lower, diag, upper), axis=-3), rhs_bottom


def rhs_bksub(matrix, rhs):
    """Back substitute the column, preserving the two half-level boundaries."""
    upper = _rhs_matrices(matrix, rhs.shape[-1])[..., :-1, _UPPER, :]
    half_levels = (jnp.arange(rhs.shape[-1]) == _TTE) | (jnp.arange(rhs.shape[-1]) == _THVAR)

    def substitute(below, inputs):
        k, value, coeff = inputs
        active = ~(half_levels & (k == rhs.shape[-2] - 2))
        value = jnp.where(active, value - below * coeff, value)
        return value, value

    _, above = jax.lax.scan(
        substitute, rhs[..., -1, :],
        (jnp.arange(rhs.shape[-2] - 1), jnp.moveaxis(rhs[..., :-1, :], -2, 0),
         jnp.moveaxis(upper, -2, 0)), reverse=True,
    )
    return jnp.concatenate((jnp.moveaxis(above, 0, -2), rhs[..., -1:, :]), axis=-2)


def vdiff_down(column, surface, dt, cfg=IconVdiffConfig(), *, ufric, top_height,
               iaes=False, isrfc_type=0, angular_velocity=constants.Omega_icon):
    """Column TTE downward sweep, through forward elimination.

    A surface solver may call atm_exchange_coeff independently to obtain the
    atmospheric diagnostics needed when constructing its exchange inputs.
    Pass None for ufric outside prescribed-flux mode or top_height outside AES.
    """
    ground = column.z_half[..., -1:]
    ghf, ghh = column.z_full - ground, column.z_half - ground
    inv_mass = 1.0 / column.mass
    inv_mass_half = 2.0 / (column.mass[..., :-1] + column.mass[..., 1:])
    exchange = atm_exchange_coeff(column, ghf, ghh, dt, cfg, iaes=iaes, isrfc_type=isrfc_type,
                                  ufric=ufric, angular_velocity=angular_velocity, top_height=top_height)
    factor = _append_level(exchange.factor, surface.factor) * (_TPFAC1 * dt)
    tte = _append_level(exchange.tte, surface.tte_fixed if isrfc_type == 1 else surface.tte)
    thvar_bottom = exchange.thvar[..., -1] if surface.thvar is None else surface.thvar
    thvar = _append_level(exchange.thvar, thvar_bottom)
    ri = _append_level(exchange.ri, surface.ri)
    mixlen = _append_level(exchange.mixlen, jnp.full_like(surface.factor, _SURFACE_MIXLEN))
    matrix, matrix_bottom = matrix_setup_elim(
        _append_level(exchange.km, surface.km), exchange.kh, surface.kh_tile,
        _append_level(exchange.kv, surface.kv), _append_level(exchange.kte, surface.kte),
        _append_level(exchange.kth, surface.kth), factor, inv_mass, inv_mass_half,
        isrfc_type=isrfc_type,
    )
    rhs, rhs_bottom = rhs_setup(column, exchange.heat, tte, thvar, matrix, inv_mass, dt,
                                surface.kh_tile.shape[-1])
    return IconVdiffDown(exchange, factor[..., -1], ri, mixlen, tte, thvar, matrix,
                         matrix_bottom, rhs_elim(matrix, rhs), rhs_bottom)


def vdiff_tendencies(column, heat, tte, thvar, rhs, dt, km_tile, fraction,
                     ocean_u, ocean_v, wstar_tile, roughness_tile, cfg=IconVdiffConfig(), *,
                     idx_water=None):
    """Recover ICON tendencies, including the dry-static-energy conversion and KE heating."""
    inv_dt = 1.0 / dt
    u, v = column.u, column.v
    u_new = vdiff_new_time_value(rhs[..., _U], u, scaled=True)
    v_new = vdiff_new_time_value(rhs[..., _V], v, scaled=True)
    dissipation = 0.5 * (u**2 - u_new**2 + v**2 - v_new**2)

    def accumulate(total, value):
        return total + value, None

    dissipation_rate = dissipation * column.mass * inv_dt
    kinetic_dissipation, _ = jax.lax.scan(
        accumulate, jnp.zeros_like(dissipation_rate[..., 0]),
        jnp.moveaxis(dissipation_rate, -1, 0),
    )
    heat_new = vdiff_new_time_value(rhs[..., _HEAT], heat, scaled=True)
    enthalpy = heat_new + dissipation - column.geopotential

    if idx_water is not None:
        p = fraction[..., idx_water]
        speed_sq = (
            (_TPFAC1 * rhs[..., -1, _U] - ocean_u)**2
            + (_TPFAC1 * rhs[..., -1, _V] - ocean_v)**2
            + (cfg.wmc * wstar_tile[..., idx_water])**2
        )
        speed = max_rel(_RELATIVE_WIND_MIN, safe_sqrt(speed_sq), cfg.limiter_rel_width)
        drag = km_tile[..., idx_water] * speed
        root_drag = safe_sqrt(drag)
        # Compute the finite limiting value when surface exchange is zero.
        viscous = constants.nu_air / jnp.where(root_drag > 0, root_drag, 1.0)
        viscous = min_rel(_VISCOUS_ROUGHNESS_CAP_M, viscous, cfg.limiter_rel_width)
        viscous = jnp.where(root_drag > 0, viscous, _VISCOUS_ROUGHNESS_CAP_M)
        ocean_roughness = drag * _CCHAR * _RGRAV + _VISCOUS_COEFF * viscous
        ocean_roughness = max_rel(cfg.z0m_min, ocean_roughness, cfg.limiter_rel_width)
        ocean_roughness = if_(_step(p, cfg.presence_width), ocean_roughness, cfg.z0m_oce)
        roughness_tile = jnp.where(jnp.arange(roughness_tile.shape[-1]) == idx_water,
                                   ocean_roughness[..., None], roughness_tile)

    area_roughness = fraction * roughness_tile
    roughness, _ = jax.lax.scan(
        accumulate, jnp.zeros_like(area_roughness[..., 0]),
        jnp.moveaxis(area_roughness, -1, 0),
    )
    updated_tte = _append_level(
        vdiff_new_time_value(rhs[..., :-1, _TTE], tte[..., :-1], scaled=True), tte[..., -1],
    )
    updated_thvar = max_rel(
        _TTE_MIN, vdiff_new_time_value(rhs[..., _THVAR], thvar, scaled=True), cfg.limiter_rel_width,
    )
    qv_new = vdiff_new_time_value(rhs[..., _QV], column.qv, scaled=True)
    return IconVdiffTendencies(
        (rhs[..., _U] - _TPFAC2 * u) * inv_dt,
        (rhs[..., _V] - _TPFAC2 * v) * inv_dt,
        (enthalpy - column.temperature * constants.c_pd) * inv_dt * column.mass,
        (qv_new - column.qv) * inv_dt,
        (rhs[..., _QL] - _TPFAC2 * column.ql) * inv_dt,
        (rhs[..., _QI] - _TPFAC2 * column.qi) * inv_dt,
        (rhs[..., _TRACERS:] - _TPFAC2 * column.tracers) * inv_dt,
        vdiff_new_time_value(rhs[..., _QVAR], column.qvar, scaled=True),
        updated_tte, updated_thvar, kinetic_dissipation, roughness, roughness_tile,
    )


def vdiff_up(column, down, rhs, dt, km_tile, fraction, ocean_u, ocean_v, wstar_tile,
             roughness_tile, cfg=IconVdiffConfig(), *, idx_water=None):
    """Complete the column after coupling the surface boundary."""
    solution = rhs_bksub(down.matrix, rhs)
    tendencies = vdiff_tendencies(
        column, down.exchange.heat, down.tte, down.thvar, solution, dt, km_tile, fraction,
        ocean_u, ocean_v, wstar_tile, roughness_tile, cfg, idx_water=idx_water,
    )
    return solution, tendencies


class IconVdiffTiles(NamedTuple):
    """Host tile fractions, skin state, roughness and mass conductances."""

    fraction: jax.Array
    temperature: jax.Array
    humidity: jax.Array
    roughness: jax.Array
    momentum: jax.Array  # kg/m2/s = surface solver density times exchange velocity
    heat: jax.Array


def icon_vdiff_tiles(specs, T_low, q_low, rho_low):
    """Pack the host's (fraction, skin T, skin q, exchange) surface tiles."""
    fraction, temperature, humidity, momentum, heat, roughness = (
        jnp.stack(values, axis=-1) for values in zip(*(
            (f, jnp.where(f > 0, ts, T_low), jnp.where(f > 0, qs, q_low),
             jnp.where(f > 0, rho_low * km, 0.0),
             jnp.where(f > 0, rho_low * kh, 0.0),
             jnp.where(f > 0, z0, 0.0))
            for f, ts, qs, (km, kh, z0) in specs)))
    return IconVdiffTiles(fraction, temperature, humidity, roughness, momentum, heat)


def icon_vdiff_turbulence(
    u, v, T, q_v, carry, p_full, p_half, z_full, z_half, T_sfc, dt, config,
    *, surface_flux, tiles, q_c, q_i, phis, coriolis, lat, cloud_config=None,
    conv_precip=None,
):
    """Apply the host flux once through the NWP implicit boundary.

    The tile mass conductances are divided by ICON's boundary density.
    Bottom km and kh are tile area means. kte uses km and kth uses kh.
    The host PBL height is diagnostic and does not drive the closure.
    """
    check_icon_vdiff_carry(carry, *T.shape)
    if q_v is None or q_c is None:
        raise ValueError("icon_vdiff requires host q_v and q_c tracers")
    cfg = config.kernel
    tau_x, tau_y, sh, lh, ustar = surface_flux
    evap = surface_moisture_flux(config.surface, lh, T_sfc)
    qi = jnp.zeros_like(q_c) if q_i is None else q_i
    condensate = q_c + qi  # mo_nwp_vdiff_interface.f90:528–533
    dp = jnp.diff(p_half, axis=-1)
    mass = dp / constants.g
    virtual_factor = 1.0 + _VTMPC1 * q_v - condensate
    tv = T * virtual_factor
    cloud = compute_cloud_properties(
        T, p_full, q_v, dp, cloud_config, q_cloud=q_c, q_ice=q_i,
        lat=lat, p_half=p_half, conv_precip=conv_precip,
    ).cloud_fraction if cloud_config is not None else jnp.zeros_like(T)
    column = IconVdiffColumn(
        z_full, z_half, phis[:, None] + constants.g * z_full, mass,
        p_full, p_half, u, v, T, tv, q_v, condensate, cloud, q_c, qi,
        jnp.zeros_like(T), jnp.zeros(T.shape + (0,), T.dtype),
        jnp.zeros(T.shape[:-1] + (0,), T.dtype), carry[:, 0], carry[:, 1],
        coriolis, ustar,
    )
    p_s = p_half[:, -1]
    # mo_turb_vdiff_diag.f90:788–798, including condensate loading.
    factor = p_s / (constants.R_d_icon * tv[:, -1])
    km_tile = tiles.momentum / factor[:, None]
    kh_tile = tiles.heat / factor[:, None]
    km = jnp.sum(tiles.fraction * km_tile, axis=-1)
    kh = jnp.sum(tiles.fraction * kh_tile, axis=-1)
    theta_low = tv[:, -1] * poisson_power(constants.p_ref / p_full[:, -1])
    theta_sfc = (tiles.temperature * (1.0 + _VTMPC1 * tiles.humidity)
                 * poisson_power(constants.p_ref / p_s[:, None]))
    theta_mid = 0.5 * (theta_low[:, None] + theta_sfc)
    # Prescribed AMIP surfaces are stationary. ICON guards squared relative wind.
    wind_sq = max_rel(u[:, -1]**2 + v[:, -1]**2, _SURFACE_RI_WIND_SQ_MIN,
                      cfg.limiter_rel_width)
    ri_tile = (constants.g_icon * (z_full[:, -1] - z_half[:, -1])[:, None]
               * (theta_low[:, None] - theta_sfc) / (theta_mid * wind_sq[:, None]))
    ri = jnp.sum(tiles.fraction * ri_tile, axis=-1)
    zeros = jnp.zeros_like(km)
    surface = IconVdiffSurface(
        factor, km, zeros, km, kh,
        max_rel(_TTE_MIN, ustar**2 / cfg.f_tau0, cfg.limiter_rel_width),
        None, ri, kh_tile, None,
    )
    down = vdiff_down(column, surface, dt, cfg, ufric=None, top_height=None,
                      iaes=False, isrfc_type=0, angular_velocity=constants.Omega)
    rhs = vdiff_update_boundary(
        dt, mass[:, -1], -(sh + latent_enthalpy_correction(lh, evap, config.surface)), -evap,
        down.matrix, down.matrix_bottom, down.exchange.heat[:, -1], q_v[:, -1],
        down.rhs, uflx=-tau_x, vflx=-tau_y,
    )
    _, out = vdiff_up(
        column, down, rhs, dt, km_tile, tiles.fraction, zeros, zeros,
        jnp.zeros_like(km_tile), tiles.roughness, cfg, idx_water=None,
    )
    pblh = diagnose_pbl_height(T, q_v, u, v, p_full, z_full)
    return TurbulenceOutput(
        out.u, out.v, out.heat / (mass * constants.c_pd), out.qv,
        _append_level(down.exchange.km, zeros), _append_level(down.exchange.kh, zeros),
        sh, lh, ustar, pblh, dq_c_dt=out.ql, evap_sfc=evap,
        dq_i_dt=None if q_i is None else out.qi,
    ), jnp.stack((out.tte, out.thvar), axis=1).astype(carry.dtype)
