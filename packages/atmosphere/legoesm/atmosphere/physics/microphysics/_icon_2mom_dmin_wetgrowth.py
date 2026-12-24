"""ICON 2026.10 wet-growth diameter initialization (7de853356c).

Host float64 setup, not traced. The solver takes ICON particle
geometry and evaluates the heat-balance iteration in source order. The raw
table uses (pressure, Celsius temperature, liquid water, ice water) axis order.
The equidistant lookup uses kelvin and ICON's file round-trip arithmetic in memory.
Source and oracle evidence are recorded in rem_b/RULES_dmin.md.
"""

from __future__ import annotations

import ctypes as C
import ctypes.util
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._icon_2mom_tables import (
    PARTICLES,
    DMIN_ATTR_TOL,
    DminGeometryMismatch,
    dmin_wetgrowth_table,
    fortran_nint,
    fortran_real,
    resample_dmin_wetgrowth,
)

__physics_contract__ = {
    "summary": "Build ICON's fixed wet-growth diameter lookup during host initialization",
    "inputs": {"particle": "COSMO5 category"},
    "outputs": {"diameter": "m", "pressure": "Pa", "temperature": "degC", "qw": "kg m-3", "qi": "kg m-3"},
    "sign_convention": "Nonnegative minimum diameter for wet growth",
    "conserves": ["none"],
    "differentiable": False,
    "reference": "ICON 7de853356c, mo_2mom_mcrph_dmin_wetgrowth.f90",
    "idealized_test": "test_icon_2mom_dmin_wetgrowth.py",
}

# Fixed ICON module parameters and lookup grid (dmin_wetgrowth.f90:54–66, 102–195).
_PI = 3.14159265358  # const-ok: ICON wet-growth module's truncated pi
_R_GAS, _M_W, _M_A = 8.3145, 18.01528e-3, 28.96e-3
_R_W, _R_A = _R_GAS / _M_W, _R_GAS / _M_A
_T_0C = 273.16  # const-ok: ICON local wet-growth correlation origin
_MISS_VALUE, _MISS_THRESH, _DIAMETER_CAP = -999.99, -900.0, 999.99
_MAXITER, _START_D, _REL_TOL = 100, 5.0e-3, 1.0e-4
_N_PRES, _N_TEMP, _N_QW, _N_QI = 8, 23, 48, 48
_START_P, _DELTA_P, _START_T = 300.0e2, 100.0e2, -30.0
_START_QW, _DELTA_QW, _START_QI, _DELTA_QI = 0.6e-3, 0.2e-3, 0.6e-3, 0.2e-3
_T_STEP_1, _T_STEP_HALF = 263.0, 271.0
_GEOMETRY = ("a_geo", "b_geo", "a_vel", "b_vel")

# Fixed correlations (dmin_wetgrowth.f90:720–1245).
_VENT_SCHMIDT = 0.71 ** 0.33333
_VENT_LIMIT, _VENT_LOW, _VENT_OFFSET, _VENT_HIGH = 1.4, 0.108, 0.78, 0.308
_ICE_STICK_SLOPE = 0.09
_MOIST_DENSITY, _MOIST_RATIO, _VEL_REFERENCE_RHO = 0.61, 0.622, 1.21  # const-ok: ICON's literal 0.622 in wet-growth density
_DIFF_REF, _DIFF_POWER, _DIFF_PRESSURE = 2.26e-5, fortran_real("1.81"), 1000.0e2
_VISC_LOW, _VISC_HIGH, _VISC_T_REF, _VISC_REF = 203.16, 313.16, 296.16, 1.8325e-5
_SUTHERLAND, _SUTHERLAND_POWER, _CONDUCT_AIR = 120.0, 1.5, 0.0242
_CONDUCT_WATER_MAX_T, _CONDUCT_WATER = 60.0, (0.56905, 0.0019025, 0.000008125)
_ES_ICE_A, _ES_ICE_B, _ES_ICE_C = 610.78, 21.8745584, 7.66  # satcurve-ok: ICON wet-growth ice fit
_ES_WATER_A, _ES_WATER_B, _ES_WATER_C = 610.78, 17.2693882, 35.86  # satcurve-ok: ICON wet-growth water fit
_ES_BOLTON_A, _ES_BOLTON_B, _ES_BOLTON_C = 611.2, 17.67, 29.66  # satcurve-ok: ICON wet-growth Bolton fit
_ES_EPS, _LININT_EPS = 1.0e-6, 1.0e-20

_ICE_T = (173.16, 183.16, 193.16, 203.16, 213.16, 223.16, 233.16, 243.16, 253.16, 263.16, _T_0C)
_WATER_T = (223.16, 233.16, 243.16, 253.16, 263.16, _T_0C, 283.16, 293.16, 303.16, 313.16, 323.16)
_MELT_T = (223.16, 233.16, 243.16, 253.16, 263.16, _T_0C)
_ICE_CP = (1382., 1449., 1520., 1591., 1662., 1738., 1813., 1884., 1959., 2031., 2106.)
_WATER_CP = (5400., 4770., 4520., 4350., 4270., 4217.8, 4192.3, 4181.8, 4178.5, 4178.5, 4180.6)
_LATENT_SCALE = fortran_real("1.e6")
_LATENT_M = tuple(_LATENT_SCALE * x for x in (0.2035, 0.2357, 0.2638, 0.2889, 0.3119, 0.3337))
_LATENT_S = tuple(_LATENT_SCALE * x for x in (
    2.8236, 2.8278, 2.8316, 2.8345, 2.8366, 2.8383, 2.8387, 2.8387, 2.8383, 2.8366, 2.8345,
))
_LATENT_E = tuple(_LATENT_SCALE * x for x in (
    2.6348, 2.6030, 2.5749, 2.5494, 2.5247, 2.50084, 2.4774, 2.4535, 2.4300, 2.4062, 2.3823,
))

_FILENAME_LENGTH, _FILENAME_DECIMALS = 300, fortran_real("1e4")
_LOG10F = C.CDLL(ctypes.util.find_library("m")).log10f
_LOG10F.argtypes, _LOG10F.restype = [C.c_float], C.c_float
# ICON write/read unit factors (dmin_wetgrowth.f90:598–604, util.f90:1367–1371).
_WRITE_PRESSURE, _READ_PRESSURE = 1.0e-2, 100.0
_WRITE_WATER_DIAMETER, _READ_WATER_DIAMETER = 1.0e3, 0.001


def _filename_field(value: int) -> str:
    digits_argument = max(value, 1) if value >= 0 else max(abs(value), 1) + 1
    width = max(int(np.float32(_LOG10F(digits_argument)) + np.float32(1)), 1)
    text = str(value)
    return text.rjust(width) if len(text) <= width else "*" * width


def get_filebase_dmin_lut_file(basename: str, particle: Mapping[str, float]) -> str:
    """Replicate ICON's trimmed, fixed-length file basename for particle geometry."""
    parts = []
    for key in _GEOMETRY:
        value = float(particle[key])
        integer = int(value)
        decimal = fortran_nint((value % 1.0) * _FILENAME_DECIMALS)
        parts.append(f"_{_filename_field(integer)}.{_filename_field(decimal)}")
    return (basename.rstrip(" ") + "".join(parts))[:_FILENAME_LENGTH].rstrip(" ")


def dwg_fpi(ageo, bgeo, avel, bvel, diameter, t, p, qw, qi):
    """One fixed-point update for diameter (m), with air temperature in Celsius."""
    tk = t + _T_0C
    cwat = Cwater(tk)
    ci = Cice(tk)
    dv = diff_vap_air(tk, p)
    rho = p / (_R_A * tk * (1.0 + _MOIST_DENSITY * (_MOIST_RATIO * esat_w(tk) / p)))
    vf = vfall_graupel(ageo, bgeo, avel, bvel, diameter, t, p)
    fv = vent_v(diameter, rho, tk, vf)
    conductivity = conduct_air(tk)
    return (
        (2.0 * _PI * fv * (Lh_s(_T_0C) * dv * (esat_i(_T_0C) / _T_0C - esat_w(tk) / tk) / _R_W
                            - conductivity * t))
        / (_PI / 4.0 * vf * (e_collw(tk) * qw * (Lh_m(tk) + cwat * t) + e_colli(_T_0C) * qi * ci * t))
    )


def vent_v(diameter, rho, tk, velocity):
    viscosity = dyn_visc_air(tk) / rho
    reynolds = velocity * diameter / viscosity
    chi = _VENT_SCHMIDT * math.sqrt(reynolds)
    if chi < _VENT_LIMIT:
        return 1.0 + _VENT_LOW * (chi * chi)
    return _VENT_OFFSET + _VENT_HIGH * chi


def e_colli(tk):
    return min(math.exp(_ICE_STICK_SLOPE * (tk - _T_0C)), 1.0)


def e_collw(tk):
    return 1.0


def vfall_graupel(ageo, bgeo, avel, bvel, diameter, t, p):
    tk = t + _T_0C
    rho = p / (_R_A * tk * (1.0 + _MOIST_DENSITY * (_MOIST_RATIO * esat_w(tk) / p)))
    mass = math.pow(diameter / ageo, 1.0 / bgeo)
    return avel * math.pow(mass, bvel) * math.pow(_VEL_REFERENCE_RHO / rho, 0.5)


def _thermo_interpolate(tk, axis, values):
    temp = max(min(tk, axis[-1]), axis[0])
    step = axis[1] - axis[0]
    index = max(min(math.floor((temp - axis[0]) / step), len(axis) - 2), 0)
    return linint(values[index], values[index + 1], axis[index], axis[index + 1], temp)


def Cice(tk):
    return _thermo_interpolate(tk, _ICE_T, _ICE_CP)


def Cwater(tk):
    return _thermo_interpolate(tk, _WATER_T, _WATER_CP)


def diff_vap_air(tk, p):
    return _DIFF_REF * math.pow(tk / _T_0C, _DIFF_POWER) * (_DIFF_PRESSURE / p)


def dyn_visc_air(tk):
    temp = max(min(tk, _VISC_HIGH), _VISC_LOW)
    return (_VISC_REF * math.pow(temp / _VISC_T_REF, _SUTHERLAND_POWER)
            * (_VISC_T_REF + _SUTHERLAND) / (temp + _SUTHERLAND))


def esat_i(tk):
    if tk > _ES_ICE_C + _ES_EPS:
        return _ES_ICE_A * math.exp(_ES_ICE_B * (tk - _T_0C) / (tk - _ES_ICE_C))  # satcurve-ok: ICON esat_i verbatim
    return 0.0


def esat_w(tk):
    if tk > _ES_WATER_C + _ES_EPS:
        return _ES_WATER_A * math.exp(_ES_WATER_B * (tk - _T_0C) / (tk - _ES_WATER_C))  # satcurve-ok: ICON esat_w verbatim
    return 0.0


def esat_w_bolton(tk):
    if tk > _ES_BOLTON_C + _ES_EPS:
        return _ES_BOLTON_A * math.exp(_ES_BOLTON_B * (tk - _T_0C) / (tk - _ES_BOLTON_C))  # satcurve-ok: ICON Bolton fit verbatim
    return 0.0


def Lh_m(tk):
    return _thermo_interpolate(tk, _MELT_T, _LATENT_M)


def Lh_s(tk):
    return _thermo_interpolate(tk, _ICE_T, _LATENT_S)


def Lh_e(tk):
    return _thermo_interpolate(tk, _WATER_T, _LATENT_E)


def conduct_air(tk):
    return (_CONDUCT_AIR * math.pow(tk / _T_0C, _SUTHERLAND_POWER)
            * (_T_0C + _SUTHERLAND) / (tk + _SUTHERLAND))


def conduct_water(tk):
    temp = min(max(tk - _T_0C, 0.0), _CONDUCT_WATER_MAX_T)
    base, linear, quadratic = _CONDUCT_WATER
    return base + linear * temp - quadratic * (temp * temp)


def locate(axis: Sequence[float], x: float) -> int:
    """Return ICON's one-based bracket, including its out-of-range sentinels."""
    n = len(axis)
    lower, upper = 0, n + 1
    increasing = axis[-1] >= axis[0]
    while True:
        mid = (upper + lower) // 2
        if increasing == (x >= axis[mid - 1]):
            lower = mid
        else:
            upper = mid
        if upper - lower <= 1:
            break
    if x == axis[0]:
        return 1
    if x == axis[-1]:
        return n - 1
    return lower


def linint(x1, x2, y1, y2, y):
    if abs(y2 - y1) < _LININT_EPS:
        return x1
    return x1 + (x2 - x1) / (y2 - y1) * (y - y1)


def _iterate_diameter(geometry, t, p, qw, qi):
    old, change, calls = _START_D, 1.0, 0
    while abs(change) > _REL_TOL and calls < _MAXITER:
        calls += 1
        new = dwg_fpi(*geometry, old, t, p, qw, qi)
        change = (new - old) / old
        old = new
        if new <= 0.0:
            break
    result = _MISS_VALUE if abs(change) > _REL_TOL else min(new, _DIAMETER_CAP)
    return result, calls


def _fill_missing(plane):
    """Apply ICON's three correction steps to one (qw, qi) plane, in-place."""
    nw, ni = plane.shape
    for levels in (range(ni), range(ni - 1, -1, -1)):
        for l in levels:
            for k in range(nw):
                if plane[k, l] < _MISS_THRESH:
                    if l == levels.start:
                        direction = levels.step
                        candidates = (l + direction * offset for offset in (1, 2, 3))
                        source = next((j for j in candidates if plane[k, j] >= 0.0), None)
                        if source is None:
                            raise ValueError("ICON dmin fill has no defined neighbour index")
                    elif l > 0:
                        source = l - 1
                    else:
                        raise ValueError("ICON dmin fill refers to index zero")
                    plane[k, l] = plane[k, source]

    if np.any(plane < _MISS_THRESH):
        for l in range(ni):
            for k in range(nw):
                if plane[k, l] < _MISS_THRESH:
                    valid = plane[k, plane[k] > _MISS_THRESH]
                    total = 0.0
                    for value in valid:
                        total += float(value)
                    plane[k, l] = total / len(valid) if len(valid) else _MISS_VALUE
        plane[plane < _MISS_THRESH] = _DIAMETER_CAP


def _lookupcreate(species, *, particle=None):
    geometry = tuple((PARTICLES[species] if particle is None else particle)[key] for key in _GEOMETRY)
    pres = [_START_P + i * _DELTA_P for i in range(_N_PRES)]
    temp, step = [_START_T], 2.0
    for _ in range(1, _N_TEMP):
        if temp[-1] + _T_0C > _T_STEP_1:
            step = 1.0
        if temp[-1] + _T_0C > _T_STEP_HALF:
            step = 0.5
        temp.append(temp[-1] + step)
    qw = [_START_QW + k * _DELTA_QW for k in range(_N_QW)]
    qi = [_START_QI + l * _DELTA_QI for l in range(_N_QI)]
    shape = (_N_PRES, _N_TEMP, _N_QW, _N_QI)
    before_fill = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.int64)
    for j, t in enumerate(temp):
        if t >= 0.0:
            continue
        for i, p in enumerate(pres):
            for l, ice in enumerate(qi):
                for k, water in enumerate(qw):
                    before_fill[i, j, k, l], counts[i, j, k, l] = _iterate_diameter(geometry, t, p, water, ice)

    table = before_fill.copy()
    for j in range(_N_TEMP):
        for i in range(_N_PRES):
            plane = table[i, j]
            if np.any(plane < _MISS_THRESH):
                _fill_missing(plane)

    lookup = dict(n=np.asarray(shape, dtype=np.int64), x1=np.asarray(pres), x2=np.asarray(temp),
                  x3=np.asarray(qw), x4=np.asarray(qi), ltable=table)
    return lookup, counts, before_fill


def dmin_wetgrowth_lookupcreate(species: str, *, particle=None) -> dict:
    """Generate the raw ICON lookup using the selected particle geometry.

    Without a particle override, use the COSMO5 geometry for the species.
    The float64 table and x1–x4 axes are in (Pa, Celsius, kg/m³, kg/m³) order.
    Call :func:`resample_generated_dmin` for the equidistant runtime layout.
    """
    if species not in ("hail", "graupel"):
        raise ValueError("wet-growth lookup requires COSMO5 hail or graupel")
    lookup, _, _ = _lookupcreate(species, particle=particle)
    return lookup


def resample_generated_dmin(raw: Mapping[str, np.ndarray]) -> dict:
    """Convert the generated table to the equidistant runtime layout, in SI."""
    x1 = raw["x1"] * _WRITE_PRESSURE * _READ_PRESSURE
    x2 = raw["x2"] + constants.T_freeze
    x3 = raw["x3"] * _WRITE_WATER_DIAMETER * _READ_WATER_DIAMETER
    x4 = raw["x4"] * _WRITE_WATER_DIAMETER * _READ_WATER_DIAMETER
    table = raw["ltable"] * _WRITE_WATER_DIAMETER * _READ_WATER_DIAMETER
    return resample_dmin_wetgrowth(x1, x2, x3, x4, table)


def _read_dmin_ascii(path):
    # The legacy .dat format is already in SI, in Fortran array order.
    def read_list(file, size, convert):
        values = []
        for line in file:
            line = line.split("!", 1)[0].replace(",", " ").replace("D", "E").replace("d", "e")
            for token in line.split():
                repeats, _, value = token.rpartition("*")
                value = re.sub(r"(?<=[\d.])(?=[+-]\d+$)", "E", value)  # Fortran 1.0-03 is 1.0E-03
                count = int(repeats) if repeats else 1
                values.extend([convert(value)] * min(count, size - len(values)))
                if len(values) == size:
                    return values
        raise ValueError(f"{path}: incomplete ICON Dmin ASCII record")

    with path.open() as file:
        n = read_list(file, 4, int)
        axes = [np.array(read_list(file, size, float)) for size in n]
        table = np.fromiter((read_list(file, 1, float)[0] for _ in range(math.prod(n))), dtype=np.float64,
                            count=math.prod(n)).reshape(n, order="F")
    return resample_dmin_wetgrowth(*axes, table)


def init_dmin_wg_gr_ltab_equi(species, particle, table_directory):
    """Resolve the usual and geometry-specific ICON files, then generate in memory.

    ICON also writes the generated table to the geometry-specific file. This does not.
    """
    basename = Path(table_directory) / "dmin_wetgrowth_lookup"
    alternate = basename.with_name(get_filebase_dmin_lut_file(basename.name, particle))
    for candidate in (basename, alternate):
        netcdf = Path(str(candidate) + ".nc")
        try:
            return dmin_wetgrowth_table(netcdf, particle=particle)
        except (DminGeometryMismatch, AttributeError, KeyError):
            if candidate == alternate:
                # ICON's writer cannot replace an existing alternate file.
                raise
        except OSError:  # NetCDF open failed; try the legacy ASCII name.
            ascii_file = Path(str(candidate) + ".dat")
            if ascii_file.is_file():
                return _read_dmin_ascii(ascii_file)
            if candidate == alternate and netcdf.exists():
                raise
    raw = dmin_wetgrowth_lookupcreate(species, particle=particle)
    # ICON writes geometry attributes as default REAL, then validates them on re-read.
    for key in _GEOMETRY:
        value = particle[key]
        if abs(float(np.float32(value)) - value) > DMIN_ATTR_TOL:
            raise DminGeometryMismatch(f"generated {species} Dmin metadata: {key} differs after re-read")
    return resample_generated_dmin(raw)
