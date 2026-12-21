"""IFS 49r1 and ICON AES prognostic ozone: Cariolle & Deque (1986) linear chemistry.

ORACLE.  OpenIFS 49r1 (8f6f722) ``arpifs/phys_ec/o3chem.F90`` on its 49r1
default path (su0phy.F90:930-933: ``LO3CH_SAFE = .TRUE.``, hybrid linear
ozone ``LO3CH_HLO = .TRUE.``; ``LO3CH_OLDVER``/``LO3CH_BMS`` false).  The
eight coefficients per level are the zonal fields GPINO3CH (adiab/
gpino3ch.F90) copies per Gaussian latitude:

  k1 r_clim, k2 (P-L)_clim, k3 d(P-L)/dr, k4 T_clim, k5 d(P-L)/dT,
  k6 Sigma_clim (overhead O3 column), k7 d(P-L)/dSigma, k8 (unused at HLO).

Each level is solved implicitly in its own mixing ratio and in the overhead
column (built top-down from the already-updated levels above):

  r* = [r + dt (k2 + k5 (T'-k4) + k7 (Sigma-k6) - k1 k3)]
       / [1 - dt (k3 + k7 (p_full - p_half_above)/g)],
  r_new = max(1e-9, r*),  T' = clamp(T, k4 - 15 K, k4 + 15 K).

RULE 5 (vote V7, oracle_audit/ifs_port/wms_ozone/VOTES.md): the 15 K
temperature clamp is a smooth_clamp of width ``t_clamp_width_K`` and the
1e-9 floor a linear smooth_max of width ``floor_rel_width * 1e-9``
(0 = O3CHEM's hard forms).  Checked against the running oracle in
``tests/atmosphere/test_ifs_wms_ozone_oracle.py``.

ICON variant. ICON release-2026.10 (7de853356c), ``mo_lcariolle.f90`` and
``mo_interface_aes_car.f90``. The linear source is explicit and positive
for net ozone production. The kernel uses mol/mol ozone and molecules/cm²
of overhead ozone, then returns kg/kg/s. In ICON order, a1 is mol/mol/s, a2
is s⁻¹, a3 is mol/mol, a4 is mol/mol/s/K, a5 is K, a6 is mol/mol/s per
molecule/cm², a7 is molecules/cm² and a8 is s⁻¹ (additive, negative for loss).

KNOWN DIFFERENCES. The wired variant uses the packaged IFS HLO coefficients
converted to ICON units (a8 = 0), Gaussian latitude interpolation, and IFS
month weights. Initialization remains the existing IFS cold start. The
explicit ICON source uses the input column and has no chemistry floor,
IFS safety clamp or climatological top seed. The daylight cold switch
uses a C1 0.1 K band on the warm side of 195 K. Its peak gap is
3.21e-10 kg/kg/s on the synthetic a8 fixture and zero on the real table.
Set temperature_width_K=0 for the literal hard switch. See
.physics-validator/icon_oracle/cariolle/RULES.md for the compiled oracle,
fixture differences and per-column gaps.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.radiation.solar import (
    CIRCULAR_ORBIT_OBLIQUITY_DEG,
    cos_zenith_angle,
)
from legoesm.core.smooth import smooth_clamp, smooth_max, step_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "Cariolle linear ozone chemistry. IFS 49r1 O3CHEM (HLO + SAFE) is "
        "implicit in the local ozone and overhead column. ICON AES uses "
        "the explicit source on the input column."
    ),
    "inputs": {
        "o3": "kg/kg (ozone mass mixing ratio)", "T": "K",
        "p_full": "Pa", "p_half": "Pa (index 0 = model top)",
        "coef": "Cariolle coefficients per level in the selected variant's units",
        "lday": "ICON daylight mask (cosine of the solar zenith angle > 1e-3)",
    },
    "outputs": {"do3_dt": "kg/kg/s (ozone tendency)"},
    "sign_convention": "Positive is net ozone production in either variant.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Cariolle and Deque 1986 (JGR 91D10); Cariolle and Teyssedre 2007 "
        "(ACP 7); OpenIFS 49r1 phys_ec/o3chem.F90, adiab/gpino3ch.F90; "
        "ICON 7de853356c mo_lcariolle.f90 and mo_interface_aes_car.f90."
    ),
    "idealized_test": (
        "tests/atmosphere/test_ifs_wms_ozone_oracle.py: matches the running "
        "49r1 O3CHEM at rel 1e-12 (fp64) on the tier-2 audit columns; "
        "test_icon_cariolle_oracle.py: ICON hard limit bitwise in fp64, "
        "stored smooth gaps and gradients at the default."
    ),
}

__param_spec__ = {
    "OzoneCariolleConfig": {
        "scheme_key": "atm.chem.OzoneCariolleConfig",
        "excluded": {
            "t_clamp_K": "oracle safety constant o3chem.F90 ZDTSAFE (fit-validity guard)",
            "o3_floor_kg_kg": "oracle positivity floor o3chem.F90 MAX(1.E-9, ZANEX)",
            "t_clamp_width_K": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "floor_rel_width": "numerics: RULE 5 smoothing width (vote V7), 0 = oracle hard form",
            "temperature_width_K": "Numerics: ICON cold-switch C1 width [K] (ICON vote V7)",
        },
        "params": {},
    },
}

N_CARIOLLE_COEF = 8
ICON_PSC_TEMPERATURE_K = 195.0  # mo_lcariolle.f90:476
ICON_DAYLIGHT_COSINE = 1.0e-3   # mo_interface_aes_car.f90:114
_ICON_POLE_LATITUDE_DEG = 90.0  # mo_lcariolle.f90:73-78
_M2_PER_CM2 = 1.0e-4
_KG_PER_G = 1.0e-3


class OzoneCariolleConfig(NamedTuple):
    # --- O3CHEM safety settings (LO3CH_SAFE) ---
    t_clamp_K: float = 15.0
    o3_floor_kg_kg: float = 1.0e-9
    # --- numerics (RULE 5) ---
    t_clamp_width_K: float = 0.01
    floor_rel_width: float = 0.01
    # --- model top (vote Y1a): start the overhead column at the climatological
    # column above the top half-level, k6 - k1*(p_full - p_half)/g, not at 0.
    # KNOWN DIFFERENCE: O3CHEM starts at 0 at IFS's ~0.01 hPa top, where that
    # column is ~0; above our 3.6 hPa top it is 4e-5..1.2e-4 kg/m2 (2-6 DU),
    # and 0 biased top-level ozone by ~8%. False = the oracle's literal form.
    seed_overhead_column: bool = True
    # --- switch: carry the o3_ifs tracer (MPAS column lane only) ---
    enabled: bool = False
    variant: str = "ifs"
    temperature_width_K: float = 0.1  # noqa: N815


def _sharp(w):
    return math.inf if w == 0.0 else 1.0 / w


def cariolle_tendency(o3, T, p_full, p_half, coef, dt,
                      cfg: OzoneCariolleConfig = OzoneCariolleConfig(),
                      g: float = constants.g):
    """O3CHEM ``PTENO3`` [kg/kg/s] (o3chem.F90:226-307, HLO + SAFE path).

    ``o3``, ``T``, ``p_full``: ``(ncol, nlev)``; ``p_half``: ``(ncol, nlev+1)``;
    ``coef``: ``(ncol, nlev, 8)``; levels top to bottom; ``dt`` = TSPHY [s].
    """
    o3 = jnp.asarray(o3)
    k = jnp.asarray(coef)
    delps = p_full - p_half[:, :-1]                     # ZDELPS
    delp = p_half[:, 1:] - p_half[:, :-1]               # PDELP
    tc = cfg.t_clamp_K
    lo, hi = k[..., 3] - tc, k[..., 3] + tc
    tt = smooth_clamp(T, lo, hi, _sharp(cfg.t_clamp_width_K))
    rapp = 1.0 - dt * (k[..., 2] + k[..., 6] * delps / g)
    floor = cfg.o3_floor_kg_kg
    s_floor = _sharp(cfg.floor_rel_width * floor)

    def level(co3, xs):
        r, t, kk, rp, dp = xs
        anex = r + dt * (kk[:, 1] + kk[:, 4] * (t - kk[:, 3])
                         + kk[:, 6] * (co3 - kk[:, 5]) - kk[:, 0] * kk[:, 2])
        anex = smooth_max(jnp.full_like(anex, floor), anex / rp, s_floor)
        return co3 + dp * anex / g, anex

    xs = (o3.T, tt.T, jnp.moveaxis(k, 1, 0), rapp.T, delp.T)
    co3_top = (k[:, 0, 5] - k[:, 0, 0] * delps[:, 0] / g
               if cfg.seed_overhead_column else jnp.zeros(o3.shape[0], o3.dtype))
    _, anex = jax.lax.scan(level, co3_top.astype(o3.dtype), xs)
    return (anex.T - o3) / dt


# ---------------------------------------------------------------------------
# Run-time coefficients and the MPAS-lane tracer module (votes C1-C5, O1-O6,
# P1-P9).  The prognostic ozone is a TRACER ONLY: radiation keeps its own
# ozone (user decision 2026-11-10).
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402

CARIOLLE_TRACER = "o3_ifs"
CARIOLLE_FILE = os.path.join(os.path.dirname(__file__), "data",
                             "cariolle_48r1_t63_cam_l32.npz")
# Votes P6a/X1a: the npz holds the deck's standard pressures built in fp32;
# an fp64 run rebuilds them 5.5e-8 apart (measured), a different coordinate
# differs by >= 1e-3, so 1e-6 accepts both precisions and refuses the rest.
_P_STD_RTOL = 1.0e-6


def load_cariolle_coefficients(p_std_full, lat_deg, path: str = CARIOLLE_FILE,
                               *, include_pressure=False):
    """Monthly coefficients on the run's columns: ``(12, ncol, nlev, 7)``.

    Verifies the npz sha256 against its json record, refuses a deck whose
    standard full-level pressures (``p_s = p_atm_std``) are not the ones the
    file was built for, and interpolates linearly in latitude to each
    column, constant beyond the outermost Gaussian rows (votes O2a, P7a).
    With include_pressure, also returns the exact table pressures in Pa."""
    raw = open(path, "rb").read()
    meta = json.load(open(os.path.splitext(path)[0] + ".json"))
    if hashlib.sha256(raw).hexdigest() != meta["npz_sha256"]:
        raise ValueError(f"{path}: sha256 does not match its json record")
    d = np.load(path)
    p_file = np.asarray(d["p_std_full"], np.float64)
    p_run = np.asarray(p_std_full, np.float64).reshape(-1)
    if p_run.shape != p_file.shape or not np.allclose(
            p_run, p_file, rtol=_P_STD_RTOL, atol=0.0):
        raise ValueError(
            f"Cariolle coefficients were built for {str(d['vertical_coord'])} "
            f"({p_file.size} levels); this run's standard pressures differ. "
            "Rebuild with scripts/data/build_ifs_cariolle_coefficients.py.")
    lat_f = np.asarray(d["lat_deg"], np.float64)[::-1]         # south to north
    coef = np.asarray(d["coef"], np.float64)[..., ::-1]         # (12, 7, nlev, nlat)
    lat = np.asarray(lat_deg, np.float64).reshape(-1)
    out = np.empty((12, lat.size, p_file.size, coef.shape[1]))
    for m in range(12):
        for j in range(coef.shape[1]):
            for k in range(p_file.size):
                out[m, :, k, j] = np.interp(lat, lat_f, coef[m, j, k])
    return (out, p_file) if include_pressure else out


def cariolle_month_weights(day_of_year: float):
    """UPDO3CH time weights (updo3ch.F90:175-197) on the noleap calendar:
    ``(month1, month2, w1)`` with 0-based months; the monthly fields sit on
    day 15, ``w1 = (IJT2 - IJOUR) / (IJT2 - IJT1)`` with IJOUR the integer
    day of month of 1-based ``day_of_year``."""
    from legoesm.forcing.time_utils import (
        NOLEAP_DAYS_PER_MONTH, NOLEAP_MONTH_STARTS)
    doy = int(math.floor(day_of_year)) - 1                    # 0-based
    imois = max(m for m in range(12) if NOLEAP_MONTH_STARTS[m] <= doy)
    ijour = doy - NOLEAP_MONTH_STARTS[imois] + 1
    if ijour >= 15:
        m1, m2 = imois, (imois + 1) % 12
        ijt1, ijt2 = 15, 15 + NOLEAP_DAYS_PER_MONTH[m1]
    else:
        m1, m2 = (imois - 1) % 12, imois
        ijt1, ijt2 = 15 - NOLEAP_DAYS_PER_MONTH[m1], 15
    return m1, m2, (ijt2 - ijour) / (ijt2 - ijt1)


def cariolle_daily_coefficients(monthly, day_of_year: float):
    """``(ncol, nlev, ncoef)`` coefficients for one model day (vote C3a)."""
    m1, m2, w1 = cariolle_month_weights(day_of_year)
    return w1 * monthly[m1] + (1.0 - w1) * monthly[m2]


def icon_cariolle_coefficients(ifs_coef):
    """Convert loaded IFS k1..k7 to ICON a1..a8 along the last axis."""
    k1, k2, k3, k4, k5, k6, k7 = np.moveaxis(ifs_coef, -1, 0)
    amd, amo3 = constants.M_air_ecrad, constants.M_gas_ecrad["o3"]
    # From kg/m² to molecules/cm², using ICON's constants.
    column_scale = constants.N_A_icon * _M2_PER_CM2 / (amo3 * _KG_PER_G)
    return np.stack((k2 * amd / amo3, k3, k1 * amd / amo3, k5 * amd / amo3,
                     k4, k7 * (amd / amo3) / column_scale, k6 * column_scale,
                     np.zeros_like(k1)), axis=-1)


def lcariolle_init_geometry(rlat_deg):
    """Pad the host latitude table with poles (mo_lcariolle.f90:71-81).

    Return the float64 geometry and interior spacing in radians, and the
    south-to-north flag.
    """
    rlat_deg = np.asarray(rlat_deg, dtype=np.float64)
    l_lat_sn = bool(rlat_deg[0] < 0.0)
    first_pole = -_ICON_POLE_LATITUDE_DEG if l_lat_sn else _ICON_POLE_LATITUDE_DEG
    geometry = np.concatenate(([first_pole], rlat_deg, [-first_pole]))
    geometry *= math.acos(-1.0) / 180.0
    return geometry, np.abs(geometry[1] - geometry[2]), l_lat_sn


def read_fill_array(a):
    """Pad ICON coefficients (latitude, pressure, month, coefficient).

    Latitude pads repeat the edge rows and month pads wrap December/January
    (mo_lcariolle.f90:103-110).
    """
    a = jnp.concatenate((a[:, :, -1:], a, a[:, :, :1]), axis=2)
    return jnp.concatenate((a[:1], a, a[-1:]), axis=0)


def lcariolle_pres_intp_li(p, plev):
    """ICON pressure weights and zero-based indices (ascending table in Pa)."""
    # GE advances past an exact knot. The Fortran search carries its lower
    # bound from the previous level, including when target pressures decrease.
    upper = jnp.searchsorted(plev, p, side="right")
    upper = jax.lax.cummax(jnp.where(jnp.isnan(p), 0, upper), axis=1)
    lo = jnp.maximum(upper - 1, 0)
    hi = jnp.minimum(upper, plev.size - 1)
    edge = lo == hi
    span = jnp.where(edge, 1.0, plev[hi] - plev[lo])
    w1 = jnp.where(edge, 0.5, (plev[hi] - p) / span)
    return w1, 1.0 - w1, lo, hi


def lcariolle_lat_intp_li(lat, rlat, delta_lat, south_to_north):
    """ICON weights on the uniform interior grid with two padded poles [rad]."""
    order = jnp.where(south_to_north, 1, -1)
    inv_delta = 1.0 / delta_lat
    i1 = jnp.maximum((order * (lat - rlat[1]) * inv_delta + 1.0).astype(jnp.int32), 0)
    w2 = order * (lat - rlat[i1]) * inv_delta
    return 1.0 - w2, w2, i1, i1 + 1


def _icon_pressure_coefficients(a, p, plev):
    w1, w2, i1, i2 = lcariolle_pres_intp_li(p, plev)
    col = jnp.arange(p.shape[0])[:, None]
    return w1[..., None] * a[col, i1] + w2[..., None] * a[col, i2]


def lcariolle_interpolate(a, p, plev, latitude_weights, month1, month2, w1, w2):
    """ICON time, latitude, then pressure interpolation on a padded table."""
    at = w1 * a[:, :, month1] + w2 * a[:, :, month2]
    lat1, lat2, ilat1, ilat2 = latitude_weights
    al = lat1[:, None, None] * at[ilat1] + lat2[:, None, None] * at[ilat2]
    return _icon_pressure_coefficients(al, p, plev)


def lcariolle_init_o3(a, p, plev, latitude_weights, month1, month2, w1, w2):
    """Initial ozone VMR from a3 (mo_lcariolle.f90:156-175)."""
    return lcariolle_interpolate(
        a[..., 2:3], p, plev, latitude_weights, month1, month2, w1, w2)[..., 0]


def lcariolle_o3_column(vmr, vmr2molm2, ldown=True):
    """Overhead column at each layer midpoint in mol/m², in input order."""
    half = 0.5 * vmr * vmr2molm2
    if not ldown:
        half = half[:, ::-1]

    def layer(column, pair):
        previous, current = pair
        column = (column + previous) + current
        return column, column

    top = half[:, 0]
    _, rest = jax.lax.scan(layer, top, (half[:, :-1].T, half[:, 1:].T))
    column = jnp.concatenate((top[:, None], rest.T), axis=1)
    return column if ldown else column[:, ::-1]


def lcariolle_do3dt(vmr, temperature, vmr2molm2, coef, lday, *, ldown=True,
                    temperature_width_K=OzoneCariolleConfig().temperature_width_K):  # noqa: N803
    """ICON explicit source in mol/mol/s using coefficients at model levels."""
    column = lcariolle_o3_column(vmr, vmr2molm2, ldown)
    column = column * constants.N_A_icon * _M2_PER_CM2
    a1, a2, a3, a4, a5, a6, a7, a8 = jnp.moveaxis(coef, -1, 0)
    source = a1 + a2 * (vmr - a3) + a4 * (temperature - a5) + a6 * (column - a7)
    validate_smoothing_width("temperature_width_K", temperature_width_K)
    if temperature_width_K == 0:
        active = lday[:, None] & (temperature <= ICON_PSC_TEMPERATURE_K)
        return jnp.where(active, source + a8 * vmr, source)
    cold = 1.0 - step_rel(temperature - ICON_PSC_TEMPERATURE_K, 1.0, temperature_width_K)
    return jnp.where(lday[:, None], source + cold * (a8 * vmr), source)


def icon_cariolle_aux(o3, p_half, g):
    """mo_interface_aes_car.f90:105-106 with hydrostatic layer mass dp/g."""
    amd, amo3 = constants.M_air_ecrad, constants.M_gas_ecrad["o3"]
    mair = (p_half[:, 1:] - p_half[:, :-1]) / g
    return o3 * amd / amo3, mair / amd * 1.0e3


def icon_cariolle_tendency(o3, temperature, p_full, p_half, coef, plev, lday,
                           cfg=OzoneCariolleConfig(), g=constants.g):
    """Explicit ICON ozone tendency [kg/kg/s] from column-local table data."""
    vmr, vmr2molm2 = icon_cariolle_aux(o3, p_half, g)
    al = _icon_pressure_coefficients(coef, p_full, plev)
    do3_vmr = lcariolle_do3dt(
        vmr, temperature, vmr2molm2, al, lday, temperature_width_K=cfg.temperature_width_K)
    return do3_vmr * constants.M_gas_ecrad["o3"] / constants.M_air_ecrad


def make_cariolle_physics(cfg: OzoneCariolleConfig, dt: float, *,
                          orbit=None, obliquity=CIRCULAR_ORBIT_OBLIQUITY_DEG):
    """MPAS-lane chemistry tendency of the advected ``o3_ifs`` tracer on
    the pre-physics state. Both variants take ``forcing["cariolle_coef"]``.
    IFS uses the physics time step as TSPHY. ICON uses the supplied table
    pressures and the per-step calendar for the daylight mask."""
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticTendencies

    if cfg.variant not in ("ifs", "icon"):
        raise ValueError(f"Unknown Cariolle ozone variant {cfg.variant!r}")

    def physics_fn(state, mesh, sigma_coord, forcing=None):
        coef = None if forcing is None else forcing.get("cariolle_coef")
        if coef is None:
            raise ValueError("ifs_ozone_chem: no cariolle_coef in the forcing")
        o3 = state.tracers[CARIOLLE_TRACER].data
        T = state.T.data
        p_s = state.p_s.data
        p_full = sigma_coord.pressure_at_full(p_s).reshape(T.shape)
        p_half = sigma_coord.pressure_at_half(p_s).reshape(
            T.shape[0], T.shape[1] + 1)
        coef = jnp.asarray(coef, T.dtype)
        if cfg.variant == "icon":
            plev = forcing.get("cariolle_plev")
            doy = forcing.get("day_of_year")
            sod = forcing.get("seconds_of_day")
            if plev is None or doy is None or sod is None:
                raise ValueError("ICON Cariolle requires cariolle_plev, day_of_year "
                                 "and seconds_of_day in the forcing")
            mu0 = cos_zenith_angle(mesh.latCell, mesh.lonCell, doy, sod / 3600.0,
                                   obliquity=obliquity, orbit=orbit)
            do3 = icon_cariolle_tendency(
                o3, T, p_full, p_half, coef, jnp.asarray(plev, T.dtype),
                mu0 > ICON_DAYLIGHT_COSINE, cfg)
        else:
            do3 = cariolle_tendency(o3, T, p_full, p_half, coef, dt, cfg)
        zero = jnp.zeros_like
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=zero(state.u.data), name="du_dt_o3chem"),
            dv_dt=(None if state.v is None
                   else state.v.replace(data=zero(state.v.data), name="dv_dt_o3chem")),
            dT_dt=state.T.replace(data=zero(T), name="dT_dt_o3chem"),
            dp_s_dt=state.p_s.replace(data=zero(p_s), name="dp_s_dt_o3chem"),
            dphis_dt=state.phis.replace(data=zero(state.phis.data), name="dphis_dt_o3chem"),
            tracer_tendencies={CARIOLLE_TRACER: Field(
                data=do3, name="do3_ifs_dt", dims=state.T.dims, units="kg/kg/s")},
        )

    physics_fn._wants_forcing = True
    physics_fn.reset_state = lambda: None
    return physics_fn
