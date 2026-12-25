"""ICON's upper-atmosphere ion drag, molecular diffusion, frictional heating, and the arithmetic around them.

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/upatmo/physics/``:

* ``mo_upatmo_phy_iondrag.f90`` ``iondrag`` (:81): :func:`icon_ion_drag`.  Drag of the ions on the wind, with its
  Lorentz (Hall) part, and the heat from the lost kinetic energy (Hong and Lindzen 1976);
* ``mo_upatmo_phy_vdfmol.f90`` ``vdf_mol`` (:72): :func:`icon_molecular_diffusion` of temperature, wind and tracers;
* ``mo_upatmo_phy_fric.f90`` ``fric_heat`` (:25): :func:`icon_friction_heating`, the heat from the same viscosity;
* ``mo_upatmo_phy_diag.f90`` ``update_diagnostic_variables`` (:62): :func:`icon_dry_air_mass_and_cp`,
  :func:`icon_n2_mass_mixing_ratio`, :func:`icon_gas_columns`;
* ``mo_upatmo_phy_setup.f90`` ``init_upatmo_phy_nwp`` (:49): :func:`icon_upatmo_gravity`,
  :func:`icon_shortwave_efficiency`.  The molar mass of dry air it stores is ``constants.M_air_ecrad``;
* ``mo_nwp_upatmo_interface.f90`` ``nwp_upatmo_interface`` (:93): :func:`icon_total_temperature_tendency`,
  :func:`icon_exner_tendency`; ``nwp_upatmo_update`` (:1439): :func:`icon_vapour_update`.

Standalone functions, nothing is wired.

HARD LIMIT.  With ``IconUpatmoDragConfig(**ICON_UPATMO_DRAG_HARD_LIMIT)`` the branches, the arithmetic and its order are ICON's:
bitwise equal to the compiled routines on the 295 banked arrays
(``.physics-validator/icon_oracle/upatmo_drag_diffusion_inputs/RULES.md``) in float64 when ``exp``, ``log``, ``sin``,
``tan`` and ``atan`` are glibc's and XLA runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``.  With
XLA's own functions and default flags the largest differences in the bank's ``*_columns`` cases, relative to the largest
value of the column, are 2e-14 (ion drag), 1.3e-12 (diffusion of temperature), 4e-14 (of wind and tracers) and 7e-16 (friction).

KNOWN DIFFERENCES at the default (CLAUDE.md RULE 5: the smooth form is kept, the gap is recorded).  Three functions have a
branch on model state or a singular point; the others are the same in both forms.

* ``efficiency_ramp_width`` 0.01, :func:`icon_shortwave_efficiency`: ``MIN(1, MAX(0, ...))`` is C1 within 50 m of 70 and 80 km,
  where the factor is at most 9.63e-4 smaller (70 km) or larger (80 km) than ICON's.  In ICON the height is a fixed grid
  quantity; here it may depend on temperature.
* ``positive_part_rel_width`` 0.01, :func:`icon_vapour_update`: ICON clips a layer that would lose more vapour than it holds, a
  corner at "nothing left".  With m the vapour of the layer, dm its change and b = 0.01 (|m| + |dm|), about 2 % of m, the
  default keeps ``x t (2 - t)``, ``t = x / b``, of what is left, ``x = m + dm``, for 0 < x < b, and is ICON elsewhere.  It never keeps
  more than ICON and never less than 0; the shortfall is at most 4/27 b, 0.3 % of m.  INVARIANT BROKEN: ICON conserves water
  for a conserving tendency that clips nothing; with a layer inside the band the default does not, and because ICON adds the
  excess instead of subtracting it (F6) the column loses twice the shortfall, up to 0.6 % of that layer's vapour (between once
  and twice if it holds hardly more vapour than the floor, or less).
* ``limiter_rel_width`` 0.01, :func:`icon_vapour_update`: the floor of 2.2e-13 kg/m2 under the column vapour is C1 within 1 % of
  itself, there at most 0.25 % larger than ICON's.
* ``hall_expm1`` True, :func:`icon_ion_drag`: not a branch.  ICON's Hall term holds ``x**3 / (exp(s x) - 1)`` with x the
  geopotential above 55 km: 0/0 there, NaN.  The default writes the same function as ``x**2 / s * z / expm1(z)``, ``z = s x``, with
  a finite value and derivative at 55 km.  Elsewhere the two agree to 1e-13 of the column's largest tendency on the bank
  (measured 9e-15, float64).

The recorded gaps are in ``tests/atmosphere/icon_upatmo_drag_diffusion_smooth_gaps.json``.  A layer with no vapour and no change
sits on the corner of the clip; its derivative is that of ICON's unclipped side, so that a dry layer can gain vapour.
In single precision the derivative with respect to the vapour tendency fails inside the band of the clip where there is next to
no vapour.  Measured for one layer of 1 kg/m2 that keeps 1 % of it, 300 s, powers of ten of qv: both modes right from 1e-6 down
to 1e-34 kg/kg; at 1e-35 forward NaN, because it forms dt / (0.02 qv), which passes the largest number, 3.4e38, at 4e-35, and
reverse right; at 1e-36 and 1e-37 both modes finite and WRONG, 1.00 dt for 1.26 dt: there the tendency itself, 3e-39 1/s and
less, is below the smallest normal number, 1.2e-38, and the layer counts as unchanged.

Conventions.  Arrays ``(..., nlev)``, level 0 = model top; half levels ``(..., nlev + 1)``; ``latitude`` ``(...)`` in
radians.  Pressure in Pa, molar mass in g/mol, humidity and gases in kg/kg, geopotential above ground in m2/s2.
Tendencies are positive for a gain: m/s2, K/s, 1/s.  Level ranges are ICON's: static numbers from 1, both ends included,
moved into the grid by the three kernels; the interface functions raise where ICON's loops would leave the arrays.

ICON as it is (findings F1 to F9 of RULES.md), to be weighed by whoever wires this:

* :func:`icon_ion_drag` computes the top layer for the range 1 to 0, which ICON passes when the start height lies above
  the model top; the other two kernels return zeros then (F1).  Its Hall (Lorentz) term, zero at the equator, takes more than
  half of the wind away in one step as high up as 25.3 km (step of 300 s) or 26 km (1800 s) (F2), and may have the wrong sense
  of rotation (F7, not settled).  The ``cp`` ICON passes already holds the humidity factor it is multiplied with (F3);
* :func:`icon_friction_heating` with ``heat_from_conduction`` takes the wind for the temperature at the lowest level,
  and adds K2 where the frictional part has m2/s2 (F4);
* :func:`icon_vapour_update` DOES NOT CONSERVE WATER VAPOUR: the column changes by twice the sum of the clipped changes
  (between once and twice if it held less vapour than the floor), because ICON adds what its comment subtracts (F6);
* in single precision :func:`icon_ion_drag` fails below about 23 km (F9).  The heights given here are the highest ones at which a
  failure was found (steps of 300 and 1800 s, a wind of 87 m/s, gravity 9.80665 m/s2, three activities, latitudes 0.01, 0.7 and
  1.5; height = geopotential / gravity); other steps, winds, latitudes and gravity move them.  The tendencies are NaN up to
  12.9 km.  Just above, up to 13.0 km (300 s) or 13.4 km (1800 s), they are EXACTLY 0 WITHOUT A WARNING, where ICON's formula
  takes two thirds of the wind.  Higher up the wind tendencies are right, but the derivatives of all three by gravity and
  geopotential are NaN up to 22 km (an exponential of the drag table or its forward derivative overflows), and those of the wind
  tendencies more than 1 % off themselves up to 22.7 km, and once at 59.9 km, where the derivative is next to zero.  The
  derivatives by the other inputs are NaN up to 21.4 km in forward mode with tangents for all inputs, and wrong up to 13.9 km for
  the heating in reverse mode.  Joule heating below 5e-13 K/s, found between 29 and 68 km, can be rounding error, also in its
  sign, and up to 66.5 km its derivatives can be off by more than 1 % of the largest one.  In the bank's ``iondrag_options``
  (75 to 400 km) the tendencies are accurate to 1e-5 of the column's largest value;
* in single precision the diffusion divides (new - old) by dt, so its error is the rounding of the field itself over dt, 1e-7 to
  4e-6 of the field down to 1e-10 Pa (300 s) and more in thinner air: 3e-4 of the column's largest tendency in the bank's
  ``vdfmol_columns``, up to the whole tendency where a profile is nearly uniform or the step very short (F9).

ICON's error return of ``vdf_mol`` for a pivot below 100 epsilon is not ported: with a positive time step, gravity,
molar mass and temperature, and pressure increasing downward, the matrix is 1 plus a diffusion matrix and every pivot is
at least 1.  In floating point the 1 is lost once the diffusion part passes about 1e7 (float32) or 1e16 (float64), for 300 s
in float32 where the air is thinner than about 1e-12 Pa: a uniform profile then gets a tendency, in the worst case one that
removes it in one step, and nothing warns (F9).
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    clip_q,
    fmax_gf10,
    fmin_gf10,
)
from legoesm.core.smooth import (
    max_rel,
    smooth_max_c1,
    smooth_min_c1,
    stable_div,
    validate_smoothing_width,
)
from legoesm.timestepping.tridiagonal import thomas_solve

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON upper-atmosphere column physics (release-2026.10): ion drag with Joule heating, molecular diffusion of temperature, "
        "wind and tracers, frictional heating, and the arithmetic of the interface around them (dry air, gas columns, gravity, "
        "short-wave efficiency, sum of the heating rates, Exner tendency, water vapour update)."
    ),
    "inputs": {
        "u, v": "m/s", "temperature, virtual_temperature": "K", "qv, qc, qi": "kg/kg", "gases": "kg/kg of dry air",
        "pressure, pressure_half": "Pa", "gravity": "m/s^2", "geopotential": "m^2/s^2 above ground", "molar_mass": "g/mol",
        "cp": "J/(kg K)", "latitude": "rad", "height": "m", "air_mass, dry_air_mass": "kg/m^2 of the layer", "dt": "s",
        "tracers": "kg/kg (or any unit, then the tendency is that unit per s)", "heating rates": "K/s", "dqvdt": "1/s",
        "exner, deep_atmosphere_factor, shortwave_efficiency, longwave_scaling": "1",
    },
    "outputs": {
        "dudt, dvdt": "m/s^2", "dtdt, icon_friction_heating, icon_total_temperature_tendency": "K/s", "tracers": "1/s",
        "icon_dry_air_mass_and_cp": "kg/m^2 and J/(kg K)", "icon_n2_mass_mixing_ratio": "kg/kg of dry air",
        "icon_gas_columns": "mol/mol, molecules/cm^2, molecules/cm^2", "icon_upatmo_gravity": "m/s^2",
        "icon_shortwave_efficiency": "1", "icon_exner_tendency": "1/s", "icon_vapour_update": "kg/kg",
    },
    "sign_convention": (
        "Tendencies positive = gain. Level 0 = model top, pressure increases with the level index; gas columns count from the "
        "top downward. Ion drag takes kinetic energy from the wind and gives it back as heat (dtdt >= 0); "
        "frictional heating is >= 0; molecular diffusion has no flux through either end of its level range."
    ),
    # icon_molecular_diffusion alone conserves momentum and tracer mass; icon_vapour_update DOES NOT CONSERVE WATER VAPOUR
    # (ICON's sign, F6 in RULES.md): the column changes by twice the sum of the clipped changes
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c src/upatmo/physics/mo_upatmo_phy_{iondrag,vdfmol,fric,diag,setup}.f90 and "
        "mo_nwp_upatmo_interface.f90; Hong and Lindzen 1976; Banks and Kockarts 1973; Huang et al. 1998; Gill 1982."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_upatmo_drag_diffusion_oracle.py: bitwise vs the compiled oracle at the hard limit; "
        "tests/atmosphere/test_icon_upatmo_drag_diffusion_smooth.py: RULE 5 stored gaps, check_grads, column budgets."
    ),
}

__param_spec__ = {
    "IconUpatmoDragConfig": {
        "scheme_key": "atm.icon_upatmo_drag_diffusion.IconUpatmoDragConfig",
        "params": {},
        "excluded": {
            "shortwave_efficiency_min": "ICON PARAMETER; training bounds pending, no driver reads this kernel yet",
            "efficiency_ramp_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
        },
    },
}

_exp, _log, _sin, _tan, _atan = jnp.exp, jnp.log, jnp.sin, jnp.tan, jnp.arctan   # hooks: the comparison puts glibc's here

_IMPLICIT_WEIGHT = 1.5          # [-] cvdifts, mo_turb_vdiff_params.f90:45 (over-implicit)
# --- ion drag, Hong and Lindzen 1976, table on p. 152 (mo_upatmo_phy_iondrag.f90:114-129) ---
_ION_TABLE_LOW = (              # a [1], b [1], c [m], d [1], e [m]: three Chapman layers
    (6.6e4, 1.56e5, 3.0e5), (1.4, 1.0, 0.35), (150.0e3, 225.0e3, 275.0e3), (0.2, 0.0, 0.1), (1.0e3, 42.0e3, 1.0e3))
_ION_TABLE_HIGH = (
    (1.15e5, 2.75e5, 1.05e6), (1.4, 1.0, 0.20), (150.0e3, 240.0e3, 300.0e3), (0.2, 0.0, 0.1), (1.0e3, 52.0e3, 1.0e3))
_ION_DRAG_SCALE = 5.0e-10       # [1/s] zcons3
_HALL_LOG_LOW, _HALL_LOG_HIGH = 37.3, 36.7                          # [-] zalmin, zalmax
_HALL_BASE = 55.0e3             # [m] height where the Hall term starts (:215)
_HALL_CUBE, _HALL_CUBE_SCALE, _HALL_EXP_SCALE = 1.9e-17, 3.5, 3.5e-6     # (:216-217), in m2/s2 of geopotential
# --- molecular viscosity and heat conduction, Banks and Kockarts 1973 (vdfmol:160-183, fric:52-99) ---
_VISCOSITY = 1.87e-5            # [kg/(m s)] at the freezing point
_VISCOSITY_EXPONENT = 0.69      # [-]
_PRANDTL = 0.72                 # [-]
# --- interface ---
_CHEMICAL_HEAT_BASE, _CHEMICAL_HEAT_TOP = 70.0e3, 80.0e3            # [m] zeroz, onez (mo_upatmo_phy_chemheat.f90:57-58)
_VAPOUR_FLOOR = 1000.0 * 2.0**-52     # [kg/m2] eps, 1000 epsilon (interface:1480)
_KG_M2_PER_G_CM2 = 10.0         # the column amounts are per cm2, from masses per m2 (diag:520)
_MOLAR_MASS = {                 # [g/mol]
    "o3": constants.M_gas_ecrad["o3"], "o2": constants.M_o2_icon, "o": constants.M_o_icon,
    "co2": constants.M_gas_ecrad["co2"], "no": constants.M_no_icon, "n2": constants.M_n2_icon}

_C_VD = constants.c_pd - constants.R_d_icon                         # [J/(kg K)] cvd
_VTMPC2 = constants.c_pv_icon / constants.c_pd - 1.0                # [-] vtmpc2
_INV_VTMPC1 = 1.0 / (constants.R_v / constants.R_d_icon - 1.0)      # [-] inv_vtmpc1 (interface:168)
_CV_OVER_CP = _C_VD / constants.c_pd                                # [-] cvd_o_cpd (interface:169)


def _half_way(low, high):
    return tuple(0.5 * (a + b) for a, b in zip(low, high, strict=True))


_ION_DRAG = {                   # activity -> (table, exponent of the Hall term)
    "low": (_ION_TABLE_LOW, _HALL_LOG_LOW), "high": (_ION_TABLE_HIGH, _HALL_LOG_HIGH),
    "norm": (tuple(map(_half_way, _ION_TABLE_LOW, _ION_TABLE_HIGH)), 0.5 * (_HALL_LOG_LOW + _HALL_LOG_HIGH))}
_COUPLING = {"isobaric": 1.0, "isochoric": constants.c_pd / _C_VD, "entropic": constants.c_pd / _C_VD}


class IconUpatmoDragConfig(NamedTuple):
    """Options, with the defaults of ICON's namelist ``upatmo_nml``, and the smooth forms."""

    solar_activity: str = "norm"                   # nwp_solvar_type: "norm", "low" or "high"; ion drag
    heat_from_conduction: bool = False             # nwp_ldiss_from_heatdiff; frictional heating, see F4 above
    thermodynamic_coupling: str = "isochoric"      # nwp_thermdyn_cpl: "isobaric", "isochoric" or "entropic"; Exner tendency
    shortwave_efficiency_min: float = 0.23         # [-] effrswmin; share of the standard short-wave heating left above 80 km
    # --- smooth forms (CLAUDE.md RULE 5); ICON = ICON_UPATMO_DRAG_HARD_LIMIT ---
    efficiency_ramp_width: float = 0.01            # corners of the short-wave ramp at 70 and 80 km: C1 over this share of its 10 km
    positive_part_rel_width: float = 0.01          # clip of the vapour a layer has left: C1 over width x (|vapour| + |change|)
    limiter_rel_width: float = 0.01                # floor of the column vapour: C1 within about width of it (relative)
    hall_expm1: bool = True                        # Hall term with its limit at 55 km; False = ICON's form, 0/0 there


WIDTH_FIELDS = ("efficiency_ramp_width", "positive_part_rel_width", "limiter_rel_width")
ICON_UPATMO_DRAG_HARD_LIMIT = {**dict.fromkeys(WIDTH_FIELDS, 0.0), "hall_expm1": False}


class UpatmoTendencies(NamedTuple):
    dudt: jax.Array            # [m/s2]
    dvdt: jax.Array            # [m/s2]
    dtdt: jax.Array            # [K/s]
    tracers: Any = ()          # [1/s] same structure as the tracers that were given


def validate_config(cfg: IconUpatmoDragConfig) -> None:
    for name, known in (("solar_activity", _ION_DRAG), ("thermodynamic_coupling", _COUPLING)):
        if getattr(cfg, name) not in known:
            raise ValueError(f"IconUpatmoDragConfig.{name} must be one of {sorted(known)}, got {getattr(cfg, name)!r}")
    for name in WIDTH_FIELDS:
        width = getattr(cfg, name)
        validate_smoothing_width(f"IconUpatmoDragConfig.{name}", width)
        if width > 1.0:          # the corners of the ramp would meet, and the clip would take vapour from an unchanged layer
            raise ValueError(f"IconUpatmoDragConfig.{name} must not be above 1, got {width!r}")


def _kernel_levels(nlev, start_level, end_level):
    """Slice of a kernel's level range; ICON moves each end into the grid (iondrag:152-163)."""
    first, last = (min(max(1, k), nlev) for k in (start_level, nlev if end_level is None else end_level))
    return slice(first - 1, max(first - 1, last))


def _loop_levels(nlev, start_level, end_level):
    """Slice of a plain DO loop of the interface: empty if start > end, never outside the arrays."""
    end_level = nlev if end_level is None else end_level
    if start_level > end_level:
        return slice(0, 0)
    if start_level < 1 or end_level > nlev:
        raise ValueError(f"levels {start_level} to {end_level} are not inside 1 to {nlev}")
    return slice(start_level - 1, end_level)


def _on_all_levels(x, levels, nlev):
    """0 outside the level range."""
    return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(levels.start, nlev - levels.stop)])


def icon_ion_drag(u, v, qv, gravity, geopotential, cp, latitude, dt, *, start_level=1, end_level=None,
                  config: IconUpatmoDragConfig = IconUpatmoDragConfig()) -> UpatmoTendencies:
    """ICON ``iondrag``: wind tendencies by ion drag, semi-implicit in a 2x2 system per cell, and Joule heating.

    ``geopotential`` above ground; ``cp`` of moist air; ``dt`` [s]."""
    validate_config(config)
    (table, hall_log), nlev = _ION_DRAG[config.solar_activity], u.shape[-1]
    levels = _kernel_levels(nlev, start_level, end_level)
    u, v, qv, gravity, geopotential, cp = (x[..., levels] for x in (u, v, qv, gravity, geopotential, cp))
    sin_dip = _sin(_atan(-2.0 * _tan(latitude)))[..., None]                              # :200-206
    sin2_dip = sin_dip * sin_dip

    height, total = geopotential / gravity, 0.0
    for a, b, c, d, e in zip(*table, strict=True):                                       # :211-214
        s = (height - c) / (d * height + e)
        total = total + a * _exp(b * (1.0 - s - _exp(-s)))
    drag = _ION_DRAG_SCALE * total                                                       # [1/s]
    x = geopotential - _HALL_BASE * gravity
    if config.hall_expm1:        # (3.5 x)**3 / (exp(s x) - 1) = 3.5**3 / s * x**2 * z / expm1(z), z = s x: no 0/0 at x = 0
        z = _HALL_EXP_SCALE * x
        at_base = z == 0.0
        z_or_1 = jnp.where(at_base, 1.0, z)
        ratio = jnp.where(at_base, 1.0 - 0.5 * z, z_or_1 / jnp.expm1(z_or_1))
        exponent = _HALL_CUBE * _HALL_CUBE_SCALE**3 / _HALL_EXP_SCALE * (x * x) * ratio
    else:
        y = _HALL_CUBE_SCALE * x
        exponent = _HALL_CUBE * (y * y * y) / (_exp(_HALL_EXP_SCALE * x) - 1.0)
    hall = sin_dip * _exp(exponent - hall_log)                                           # [1/s], :215-217

    weight = dt * _IMPLICIT_WEIGHT
    w_drag, w_hall = weight * drag, weight * hall
    diagonal = 1.0 + w_drag * sin2_dip
    inv_det = 1.0 / (diagonal * (1.0 + w_drag) + w_hall * w_hall)
    dudt = inv_det * (-drag * diagonal * u - hall * (v + w_hall * u))                    # :218-226
    dvdt = inv_det * (-sin2_dip * drag * (1.0 + w_drag) * v + hall * (u - w_hall * v))
    du, dv = dt * dudt, dt * dvdt
    work = (u + 0.5 * du) * du + (v + 0.5 * dv) * dv                                     # kinetic energy gained, < 0; :227-230
    dtdt = -work / (dt * (1.0 + _VTMPC2 * qv) * cp)                                      # :231
    return UpatmoTendencies(*(_on_all_levels(x, levels, nlev) for x in (dudt, dvdt, dtdt)))


def _viscosity_g_rho(temperature, virtual_temperature, pressure_half, gravity, molar_mass):
    """Dynamic viscosity x gravity x density [kg2/(m3 s3)] at the interfaces between the layers (vdfmol:178-183, fric:93-99)."""
    def mean(x):
        return 0.5 * (x[..., 1:] + x[..., :-1])
    density = pressure_half[..., 1:-1] * mean(molar_mass) / (constants.R_gas_icon * 1.0e3 * mean(virtual_temperature))
    viscosity = _VISCOSITY * _exp(_VISCOSITY_EXPONENT * _log(1.0 / constants.T_freeze * mean(temperature)))
    return viscosity * mean(gravity) * density


def icon_molecular_diffusion(temperature, virtual_temperature, u, v, tracers, pressure, pressure_half, gravity, molar_mass, dt,
                             *, start_level=1, end_level=None) -> UpatmoTendencies:
    """ICON ``vdf_mol``: molecular diffusion of temperature (Prandtl number 0.72), wind and tracers, no flux at both ends.

    ``tracers``: any pytree of arrays (..., nlev), ``()`` for none."""
    nlev = temperature.shape[-1]
    levels = _kernel_levels(nlev, start_level, end_level)
    if levels.stop - levels.start < 2:
        return UpatmoTendencies(*(jnp.zeros_like(x) for x in (u, v, temperature)), jax.tree.map(jnp.zeros_like, tracers))
    p_half = pressure_half[..., levels.start:levels.stop + 1]
    t, tv, pressure, gravity, molar_mass = (
        x[..., levels] for x in (temperature, virtual_temperature, pressure, gravity, molar_mass))
    k = _viscosity_g_rho(t, tv, p_half, gravity, molar_mass)
    r = 1.0 / (pressure[..., :-1] - pressure[..., 1:])                                   # zhh, :176
    w = dt * gravity / (p_half[..., 1:] - p_half[..., :-1])                              # zrwp, :177
    kr, none = k * r, jnp.zeros_like(k[..., :1])
    # zla, zlc, zlb (:193-203): the first and the last row associate their products differently from the others
    above = jnp.concatenate([none, -w[..., 1:-1] * kr[..., :-1], -w[..., -1:] * k[..., -1:] * r[..., -1:]], axis=-1)
    below = jnp.concatenate([-w[..., :1] * k[..., :1] * r[..., :1], -w[..., 1:-1] * kr[..., 1:], none], axis=-1)
    centre = -(above + below)

    def tendency(x, prandtl):
        x = x[..., levels]
        inv_pr, explicit = 1.0 / prandtl, 1.0 - _IMPLICIT_WEIGHT
        f, g = explicit * inv_pr, 1.0 / explicit * prandtl                                # zmalpha_invpr, zinvmalpha_pr
        x_above, x_below = x[..., :-1], x[..., 1:]
        rhs = jnp.concatenate([
            (1.0 + f * centre[..., :1]) * x[..., :1] + f * below[..., :1] * x_below[..., :1],
            f * (above[..., 1:-1] * x_above[..., :-1] + (g + centre[..., 1:-1]) * x[..., 1:-1]
                 + below[..., 1:-1] * x_below[..., 1:]),
            f * above[..., -1:] * x_above[..., -1:] + (1.0 + f * centre[..., -1:]) * x[..., -1:]], axis=-1)      # :227-236
        new = thomas_solve(inv_pr * (-_IMPLICIT_WEIGHT * above), 1.0 - inv_pr * _IMPLICIT_WEIGHT * centre,
                           inv_pr * (-_IMPLICIT_WEIGHT * below), rhs)
        return _on_all_levels(1.0 / dt * (new - x), levels, nlev)

    return UpatmoTendencies(tendency(u, 1.0), tendency(v, 1.0), tendency(temperature, _PRANDTL),
                            jax.tree.map(lambda x: tendency(x, 1.0), tracers))


def icon_friction_heating(temperature, virtual_temperature, u, v, pressure, pressure_half, gravity, molar_mass, cp, *,
                          start_level=1, end_level=None, config: IconUpatmoDragConfig = IconUpatmoDragConfig()):
    """ICON ``fric_heat``: warming [K/s] by molecular viscosity in the vertical wind shear."""
    validate_config(config)
    nlev = temperature.shape[-1]
    levels = _kernel_levels(nlev, start_level, end_level)
    if levels.stop - levels.start < 2:
        return jnp.zeros_like(temperature)
    p_half = pressure_half[..., levels.start:levels.stop + 1]
    temperature, virtual_temperature, u, v, pressure, gravity, molar_mass, cp = (
        x[..., levels] for x in (temperature, virtual_temperature, u, v, pressure, gravity, molar_mass, cp))
    k = _viscosity_g_rho(temperature, virtual_temperature, p_half, gravity, molar_mass)

    def difference(x):          # centred, one-sided at both ends of the range; the last one upside down, as in ICON
        return jnp.concatenate([x[..., :1] - x[..., 1:2], x[..., :-2] - x[..., 2:], x[..., -1:] - x[..., -2:-1]], axis=-1)

    def in_layers(edge, inside):          # factor x viscosity: one interface at the ends, the sum of two inside
        return jnp.concatenate([edge * k[..., :1], inside * (k[..., :-1] + k[..., 1:]), edge * k[..., -1:]], axis=-1)

    dp = difference(pressure)
    dudp, dvdp = difference(u) * (1.0 / dp), difference(v) * (1.0 / dp)
    heating = in_layers(1.0, 0.5) * gravity / cp * (dudp * dudp + dvdp * dvdp)            # :103-125
    if config.heat_from_conduction:                                                      # :127-152
        dtdp = jnp.concatenate([difference(temperature)[..., :-1], difference(u)[..., -1:]], axis=-1) / dp      # u: F4
        heating = heating + in_layers(1.0 / _PRANDTL, 0.5 * (1.0 / _PRANDTL)) * gravity / cp * (dtdp * dtdp)
    return _on_all_levels(heating, levels, nlev)


def icon_dry_air_mass_and_cp(qv, qc, qi, air_mass, *, kstart_moist=None):
    """Mass of dry air [kg/m2] and heat capacity of moist air [J/(kg K)] of each layer (diag:288-338).

    ``kstart_moist`` (static): number of layers from the top in which ICON ignores cloud water and ice.  None (ICON: argument
    absent): in no layer.  A number is moved into 1..nlev as in ICON, so 0 means the first layer."""
    nlev = qv.shape[-1]
    above = 0 if kstart_moist is None else max(1, min(kstart_moist, nlev))
    dry = 1.0 - qv
    dry = jnp.concatenate([dry[..., :above], (dry - qc - qi)[..., above:]], axis=-1)
    return dry * air_mass, constants.c_pd + (constants.c_pv_icon - constants.c_pd) * qv


def icon_n2_mass_mixing_ratio(o3, o2, o, co2, no):
    """N2 [kg/kg dry air] as the rest of the other gases (diag:349-353, :457-469); not limited, can be negative."""
    return 1.0 - o3 - o2 - o - co2 - no


def _running_sum(x):
    """Sum from the model top down to and with each level, one level after the other from the first as in ICON;
    jnp.cumsum adds in another order."""
    def add(total, term):
        total = total + term
        return total, total
    if x.shape[-1] == 1:                       # without jit, lax.scan refuses a loop of length 0
        return x
    x = jnp.moveaxis(x, -1, 0)
    _, sums = jax.lax.scan(add, x[0], x[1:])
    return jnp.moveaxis(jnp.concatenate([x[:1], sums]), 0, -1)


def icon_gas_columns(gas, mass_mixing_ratio, dry_air_mass):
    """Volume mixing ratio [mol/mol], amount in the layer and amount from the model top down to and with the layer
    [molecules/cm2] of ``gas`` = "o3", "o2", "o", "co2", "no" or "n2" (diag:518-562)."""
    if gas not in _MOLAR_MASS:
        raise ValueError(f"icon_gas_columns: gas must be one of {sorted(_MOLAR_MASS)}, got {gas!r}")
    column = constants.N_A_icon / _MOLAR_MASS[gas] / _KG_M2_PER_G_CM2 * mass_mixing_ratio * dry_air_mass
    return constants.M_air_ecrad / _MOLAR_MASS[gas] * mass_mixing_ratio, column, _running_sum(column)


def icon_upatmo_gravity(deep_atmosphere_factor):
    """Gravity [m/s2] at height; ``deep_atmosphere_factor`` = a / (a + z), 1 in a shallow atmosphere (setup:213)."""
    return constants.g_icon * (deep_atmosphere_factor * deep_atmosphere_factor)


def icon_shortwave_efficiency(height, *, chemical_heating=True, config: IconUpatmoDragConfig = IconUpatmoDragConfig()):
    """Factor on the standard short-wave heating (setup:187-194, :227-240): 1 below 70 km, falling linearly to
    ``shortwave_efficiency_min`` at 80 km, where chemical heating takes over; 1 everywhere without chemical heating (static).
    ``height`` [m]; the two corners are rounded over ``config.efficiency_ramp_width``."""
    validate_config(config)
    if not chemical_heating:
        return jnp.ones_like(height)
    x, width = 1.0 / (_CHEMICAL_HEAT_TOP - _CHEMICAL_HEAT_BASE) * (height - _CHEMICAL_HEAT_BASE), config.efficiency_ramp_width
    ramp = smooth_min_c1(smooth_max_c1(x, 0.0, width), 1.0, width) if width else fmin_gf10(1.0, fmax_gf10(0.0, x))
    return 1.0 - (1.0 - config.shortwave_efficiency_min) * ramp


def icon_total_temperature_tendency(diffusion, friction, joule, schumann_runge, non_lte, extreme_uv, nitric_oxide, chemical,
                                    shortwave, longwave, shortwave_efficiency, longwave_scaling, *, drag_levels, radiation_levels):
    """Sum [K/s] of the upper-atmosphere heating rates at constant pressure (interface:963-1035).

    ``shortwave``, ``longwave``: heating rates of the standard radiation AT CONSTANT VOLUME.  They are not part of the sum; the
    host adds them itself, so the sum holds only what their two factors change, (factor - 1) x rate, times cv/cp.
    ``drag_levels`` (first three terms), ``radiation_levels`` (the others): (first, last) level, or None = group off."""
    total, nlev = jnp.zeros_like(diffusion), diffusion.shape[-1]
    if drag_levels is not None:
        k = _loop_levels(nlev, *drag_levels)
        total = total.at[..., k].set((total + diffusion + friction + joule)[..., k])
    if radiation_levels is not None:
        k = _loop_levels(nlev, *radiation_levels)
        total = total.at[..., k].set((
            total + schumann_runge + non_lte + extreme_uv + nitric_oxide + chemical
            + (shortwave_efficiency - 1.0) * _CV_OVER_CP * shortwave
            + (longwave_scaling - 1.0) * _CV_OVER_CP * longwave)[..., k])
    return total


def icon_exner_tendency(exner, temperature, qv, dtdt=None, dqvdt=None, *, start_level=1, end_level=None,
                        config: IconUpatmoDragConfig = IconUpatmoDragConfig()):
    """Tendency [1/s] of the Exner pressure from ``dtdt`` (at constant pressure) and ``dqvdt``; either may be None
    (interface:1153-1198).  0 outside the level range."""
    validate_config(config)
    if dtdt is None and dqvdt is None:
        raise ValueError("icon_exner_tendency needs dtdt or dqvdt")
    nlev = exner.shape[-1]
    levels = _loop_levels(nlev, start_level, end_level)
    exner, temperature, qv, dtdt, dqvdt = (
        None if x is None else x[..., levels] for x in (exner, temperature, qv, dtdt, dqvdt))
    kappa, factor = constants.R_d_icon / constants.c_pd, _COUPLING[config.thermodynamic_coupling]
    if dqvdt is None:                                                                    # three orders of evaluation in ICON
        tendency = kappa * exner * factor * dtdt / temperature
    elif dtdt is None:
        tendency = kappa * exner * dqvdt / (_INV_VTMPC1 + qv)
    else:
        tendency = kappa * exner * (factor * dtdt / temperature + dqvdt / (_INV_VTMPC1 + qv))
    return _on_all_levels(tendency, levels, nlev)


def icon_vapour_update(qv, dqvdt, air_mass, dt, *, start_level=1, end_level=None,
                       config: IconUpatmoDragConfig = IconUpatmoDragConfig()):
    """New specific humidity after ``dt`` seconds of ``dqvdt`` (interface:1817-1851), unchanged outside the level range.

    A loss larger than the vapour of a layer is clipped; the column sum of the clipped changes is then spread over the
    layers in proportion to their vapour.  ICON adds it instead of subtracting it: water vapour is not conserved (F6).
    The clip and the floor of the column vapour are smooth (``config.positive_part_rel_width``, ``limiter_rel_width``)."""
    validate_config(config)
    levels = _loop_levels(qv.shape[-1], start_level, end_level)
    if levels.stop == levels.start:
        return qv
    mass, m = air_mass[..., levels], qv[..., levels] * air_mass[..., levels]
    dm = dt * dqvdt[..., levels] * mass
    if config.positive_part_rel_width:
        left, size = m + dm, jnp.abs(m) + jnp.abs(dm)
        # None: the form for a width of 0, which this branch excludes
        kept = clip_q(Switches({"positive_part_rel_width": config.positive_part_rel_width}), None, left, size)
        created = left - kept                           # < 0 where ICON clips, > 0 inside the band, else 0
        new_dm = jnp.where((left <= 0.0) & (size > 0.0), -m, dm - created)
    else:
        clipped = m < -dm
        created, new_dm = jnp.where(clipped, m + dm, 0.0), jnp.where(clipped, -m, dm)

    def add(sums, layer):
        (total_dm, total_m), (dm_k, created_k, m_k) = sums, layer
        return (total_dm + dm_k - created_k, total_m + m_k), None

    zero = jnp.zeros(m.shape[:-1], m.dtype)
    (total_dm, total_m), _ = jax.lax.scan(add, (zero, zero), tuple(jnp.moveaxis(x, -1, 0) for x in (dm, created, m)))
    width = config.limiter_rel_width
    total_m = max_rel(total_m, _VAPOUR_FLOOR, width) if width else jnp.where(total_m < _VAPOUR_FLOOR, _VAPOUR_FLOOR, total_m)
    dm = new_dm + stable_div(m * total_dm[..., None], total_m[..., None])       # x / y; its derivative does not underflow in float32
    return qv.at[..., levels].set((m + dm) / mass)
