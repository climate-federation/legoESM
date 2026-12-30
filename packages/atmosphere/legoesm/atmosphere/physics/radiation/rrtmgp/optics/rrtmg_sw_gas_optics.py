"""Shortwave gas optics of CAM6 (RRTMG_SW, 112 g-points) for this package's solver.

Port of ``setcoef_sw`` and the fourteen ``taumol`` routines of CESM 2.1 (``rrtmg_sw_setcoef.f90``, ``rrtmg_sw_taumol.f90``,
copyright 2002-2007 AER) as one table-driven routine.  Per band and side of 95.6 hPa: absorption by two key gases through a
binary parameter, self and foreign continuum of water vapour, gases with one coefficient per g-point, Rayleigh scattering.
RRTMG hands the sun out to the g-points by the column's own gas ratio at one reference layer per band, so the solar weights
are per column.  Tables: ``rrtmg-gas-sw-g112.nc``, read out of the compiled Fortran by
``scripts/validate/oracle/rrtmg_sw/make.py``; bands in this package's order (RRTMG's last band first).

KNOWN DIFFERENCE (state-dependent switches are smooth by default): the change of tables at 95.6 hPa and the choice of the
sun's reference layer blend over ``RRTMGPConfig.rrtmg_split_width`` in ln p to either side.  A layer outside that range has
the Fortran's value (no layer of CAM's 32 levels comes closer to 95.6 hPa than 0.078 in ln p); ``0`` gives its jumps everywhere.
A gas set to zero stays zero here; the Fortran puts 1e-32 molecules per molecule of air in its place.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from legoesm.core.smooth import smoothstep_cubic

GASES = ("h2o", "co2", "o3", "ch4", "o2")                   # columns of the tables' gas index

# --- rrtmg_sw_setcoef.f90: reference atmosphere, continuum fits (AER) ---
_LN_P_SPLIT = 4.56                                          # ln(p/hPa) between the lower and the upper tables
_LN_P_REF_1, _LN_P_STEP = 6.96, 0.2                         # ln(p/hPa) of the first of 59 reference pressures, their distance
_T_REF = (
    294.20, 287.99, 278.94, 269.25, 259.83, 250.17, 240.77, 231.79, 223.06, 215.78, 215.70, 215.70, 215.70, 217.06, 218.58,
    220.18, 221.74, 223.28, 224.79, 226.55, 228.34, 231.13, 234.01, 237.03, 240.22, 243.71, 247.26, 250.85, 254.57, 258.32,
    262.16, 266.06, 269.99, 273.40, 275.36, 275.68, 273.72, 271.63, 269.55, 265.93, 262.11, 258.28, 253.60, 248.54, 243.48,
    238.09, 232.06, 226.03, 220.00, 214.35, 208.87, 203.40, 197.92, 192.90, 188.09, 183.29, 178.49, 173.94, 172.12)
_ROW_AT_1, _ROWS_PER_LN_P, _LN_P_SHIFT = 36.0, 5.0, 0.04    # reference level = trunc(36 - 5 (ln p + 0.04))
_LEVELS_BELOW, _LEVELS_ABOVE = (1, 12), (13, 58)            # reference levels the lower and the upper tables may start from
_ROW_BELOW, _ROW_ABOVE = -1, 0                              # their row in ``k`` less the level (the 13th is in both tables)
_CELLS_BELOW, _CELLS_ABOVE = 8.0, 4.0                       # cells of the binary parameter
_T_STEP = 15.0                                              # K between the five temperatures around each reference
_CONTINUUM_T_OVER_P = 296.0 / 1013.0                        # K/hPa
_SELF_T0, _SELF_T_STEP, _SELF_SKIP, _SELF_LAST = 188.0, 7.2, 7.0, 9.0
_FOREIGN_T0_BELOW, _FOREIGN_T0_ABOVE, _FOREIGN_T_STEP = 332.0, 188.0, 36.0
_BINARY_MAX = 1.0 - 1.0e-6                                  # rrsw_con oneminus
_N_BND, _N_GPT, _N_BINARY = 14, 112, 9                      # size of the tables
# --- CAM radconstants.F90 solar_ref_band_irradiance [W/m2], this package's band order ---
_BAND_IRRADIANCE = (12.89, 12.11, 20.3600000000001, 23.73, 22.43, 55.63, 102.93, 24.29, 345.74, 218.19, 347.20, 129.49, 50.15, 3.08)


@dataclasses.dataclass(frozen=True)
class RrtmgShortwaveTables:
    """The table file; g-point first, then pressure row (13 below, 47 above), temperature, binary parameter."""
    k: jax.Array
    self_continuum: jax.Array
    foreign_below: jax.Array
    foreign_above: jax.Array
    fixed_below: jax.Array
    fixed_above: jax.Array
    rayleigh_below: jax.Array
    rayleigh_above: jax.Array
    sun: jax.Array
    key_below: jax.Array
    key_above: jax.Array
    ratio_below: jax.Array
    ratio_above: jax.Array
    sun_above: jax.Array
    sun_level: jax.Array
    # what the solver reads of any shortwave table
    bnd_lims_wn: jax.Array
    g_point_to_bnd: jax.Array
    solar_src_scaled: jax.Array
    idx_gases: dict
    n_bnd: int = _N_BND
    n_gpt: int = _N_GPT

    @property
    def kmajor(self):
        return self.k


def from_tables(tables, idx_gases) -> RrtmgShortwaveTables:
    """From the arrays of ``rrtmg-gas-sw-g112.nc``; ``idx_gases``: the gas numbers of the solver's mixing ratios."""
    names = [f.name for f in dataclasses.fields(RrtmgShortwaveTables) if "rrtmg_" + f.name in tables]
    first, last = tables["bnd_limits_gpt"].T
    band = jnp.repeat(jnp.arange(_N_BND), last - first + 1, total_repeat_length=_N_GPT)
    shape = tables["solar_source_quiet"]
    return RrtmgShortwaveTables(
        **{n: tables["rrtmg_" + n] for n in names}, bnd_lims_wn=tables["bnd_limits_wavenumber"], g_point_to_bnd=band,
        solar_src_scaled=shape / jnp.sum(shape), idx_gases=dict(idx_gases))


def dry_air_column(molecules, h2o, mass_dry, mass_water):
    """RRTMG's dry air [1e20 molecules/cm2] from the solver's ``molecules`` [1/m2] per layer.  ``inatm_sw`` puts the mixing
    ratio by volume of DRY air where the mean molar mass wants that of moist air (at most 3e-4 less air)."""
    exact = mass_dry + mass_water * h2o
    return 1e-24 * molecules * exact / (((1.0 - h2o) * mass_dry + h2o * mass_water) * (1.0 + h2o))


def _above(boundary, ln_p, width):
    """1 where ln p is at or below ``boundary``, 0 above it."""
    if width == 0.0:
        return (ln_p <= boundary).astype(ln_p.dtype)
    return smoothstep_cubic(jnp.clip((boundary + width - ln_p) / (2.0 * width), 0.0, 1.0))


def _temperature_cell(T, level):
    x = (T - jnp.asarray(_T_REF, T.dtype)[level]) / _T_STEP
    cell = jnp.clip(jnp.trunc(3.0 + x), 1.0, 4.0)
    return cell.astype(int) - 1, jnp.clip(x - (cell - 3.0), -2.0, 3.0)


def _side(t, above, ln_p, T, col, continuum):
    """Gas absorption and Rayleigh optical depth (g, ...) by the tables of one side, and its binary cell per band."""
    g = jnp.arange(t.n_gpt).reshape((-1,) + (1,) * T.ndim)
    band = t.g_point_to_bnd
    levels, cells, row0 = (_LEVELS_ABOVE, _CELLS_ABOVE, _ROW_ABOVE) if above else (_LEVELS_BELOW, _CELLS_BELOW, _ROW_BELOW)
    jp = jnp.clip(jnp.trunc(_ROW_AT_1 - _ROWS_PER_LN_P * (ln_p + _LN_P_SHIFT)), *levels).astype(int)
    fp = jnp.clip(_ROWS_PER_LN_P * (_LN_P_REF_1 - _LN_P_STEP * (jp - 1) - ln_p), -2.0, 3.0)
    key, ratio = (t.key_above, t.ratio_above) if above else (t.key_below, t.ratio_below)
    shape = (-1,) + (1,) * T.ndim
    mix = col[key[:, 0]] + ratio.reshape(shape) * col[key[:, 1]]
    x = cells * jnp.minimum(col[key[:, 0]] / (mix + 1e-30), _BINARY_MAX)
    js = jnp.floor(x).astype(int)
    fs = x - js
    js_g, fs_g = js[band], fs[band]

    def at(row, jt):
        return (1.0 - fs_g) * t.k[g, row, jt, js_g] + fs_g * t.k[g, row, jt, js_g + 1]

    (jt, ft), (jt1, ft1) = _temperature_cell(T, jp - 1), _temperature_cell(T, jp)
    row = jp + row0
    gas = mix[band] * ((1.0 - fp) * ((1.0 - ft) * at(row, jt) + ft * at(row, jt + 1))
                       + fp * ((1.0 - ft1) * at(row + 1, jt1) + ft1 * at(row + 1, jt1 + 1)))
    h2o = col[0]
    if above:
        ff = jnp.clip((T - _FOREIGN_T0_ABOVE) / _FOREIGN_T_STEP - 1.0, -2.0, 3.0)
        foreign = t.foreign_above[g, 0] + ff * (t.foreign_above[g, 1] - t.foreign_above[g, 0])
        fixed, rayleigh = t.fixed_above, t.rayleigh_above.reshape(shape)
        self_ = 0.0
    else:
        y = (_FOREIGN_T0_BELOW - T) / _FOREIGN_T_STEP
        jf = jnp.clip(jnp.trunc(y), 1.0, 2.0)
        ff, jf = jnp.clip(y - jf, -2.0, 3.0), jf.astype(int) - 1
        foreign = t.foreign_below[g, jf] + ff * (t.foreign_below[g, jf + 1] - t.foreign_below[g, jf])
        y = (T - _SELF_T0) / _SELF_T_STEP
        jw = jnp.clip(jnp.trunc(y) - _SELF_SKIP, 1.0, _SELF_LAST)
        fw, jw = jnp.clip(y - (jw + _SELF_SKIP), -2.0, 3.0), jw.astype(int) - 1
        self_ = continuum[1] * (t.self_continuum[g, jw] + fw * (t.self_continuum[g, jw + 1] - t.self_continuum[g, jw]))
        fixed = t.fixed_below
        rayleigh = (1.0 - fs_g) * t.rayleigh_below[g, js_g] + fs_g * t.rayleigh_below[g, js_g + 1]
    gas = gas + h2o * (self_ + continuum[0] * foreign) + jnp.tensordot(fixed, col, axes=(1, 0))
    return gas, rayleigh, js, fs


def _sun(t, ln_p, below, cells, width):
    """The sun per g-point (112, ncol), as a share of the band's reference irradiance (adding up to 1 per band to the
    tables' digits, 3e-4, and to 2e-6 over the spectrum, as in CAM), from the binary parameter at the band's reference layer.  Columns surface first (ncol, nz); ``cells``: (js, fs) per band of the lower and upper tables."""
    level = t.sun_level[:, None, None]
    always = level <= 1                                                              # the first level is a floor
    boundary = (_ROW_AT_1 - _ROWS_PER_LN_P * _LN_P_SHIFT - level) / _ROWS_PER_LN_P
    past = jnp.where(always, 1.0, _above(boundary, ln_p[None], width))               # at or above the reference level
    # crossing the level between a layer and the one under it picks the upper layer
    cross = jnp.concatenate([jnp.zeros_like(past[..., :1]), past[..., 1:] - past[..., :-1]], -1)
    lower = below.at[:, 0].set(1.0)                                                  # a column wholly above: its first layer
    top_below = lower - jnp.concatenate([lower[:, 1:], jnp.zeros_like(lower[:, :1])], -1)              # the last layer of the lower side
    top = jnp.zeros_like(below).at[:, -1].set(1.0)
    pick_low, pick_up = cross * below, cross * (1.0 - below)
    pick_low = pick_low + top_below * (1.0 - jnp.sum(pick_low, -1, keepdims=True))
    pick_up = pick_up + top * (1.0 - jnp.sum(pick_up, -1, keepdims=True))
    share = 0.0
    for pick, (js, fs), use in ((pick_low, cells[0], t.sun_above == 0), (pick_up, cells[1], t.sun_above == 1)):
        low, high = (jax.nn.one_hot(j, _N_BINARY, dtype=fs.dtype) for j in (js, js + 1))
        hat = (1.0 - fs)[..., None] * low + fs[..., None] * high
        share = share + use[:, None, None] * jnp.sum(pick[..., None] * hat, axis=2)  # (band, ncol, binary)
    irradiance = jnp.asarray(_BAND_IRRADIANCE, ln_p.dtype)[t.g_point_to_bnd]
    return jnp.einsum("ge,gce->gc", t.sun, share[t.g_point_to_bnd]) / irradiance[:, None]


def gas_optics_all_gpts(t: RrtmgShortwaveTables, p, T, dry, mixing_ratio, width: float):
    """Absorption and Rayleigh optical depth (112, ncol, 1, nz) and the sun's share per g-point (112, ncol, 1).

    ``p`` [Pa], ``T`` [K], ``dry`` (:func:`dry_air_column`) (ncol, 1, nz), surface first with one halo cell at each end;
    ``mixing_ratio``: the five :data:`GASES`, by volume of dry air."""
    ln_p = jnp.log(p) - jnp.log(jnp.asarray(100.0, p.dtype))
    h2o = mixing_ratio[0]
    col = jnp.stack([dry * x for x in mixing_ratio])
    air = dry + col[0]
    foreign = jnp.exp(ln_p) * _CONTINUUM_T_OVER_P / T / (1.0 + h2o)
    continuum = (foreign, h2o * foreign)
    below = 1.0 - _above(_LN_P_SPLIT, ln_p, width)
    low, up = _side(t, False, ln_p, T, col, continuum), _side(t, True, ln_p, T, col, continuum)
    gas, rayleigh = (below * a + (1.0 - below) * b for a, b in zip(low[:2], up[:2]))
    inner = lambda a: a[..., 0, 1:-1]  # noqa: E731
    sun = _sun(t, inner(ln_p), inner(below), [(inner(s[2]), inner(s[3])) for s in (low, up)], width)
    return gas, air * rayleigh, sun[:, :, None]
