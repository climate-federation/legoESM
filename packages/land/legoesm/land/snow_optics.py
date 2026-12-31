"""Brightness of layered snow and growth of its grains, as in CLM5.

Brightness (SNICAR; Flanner et al. 2007, doi:10.1029/2006JD008003; CESM2
``SnowSnicarMod.F90::SNICAR_RT``): two streams (Toon et al. 1989,
doi:10.1029/JD094iD13p16287) through the snow layers in five bands, one visible and four
near infrared, over the ground's own brightness, for direct and for diffuse light.  The
optical properties of the grains come from their effective radius.

Grain growth (Flanner and Zender 2006, doi:10.1029/2005JD006834; ``SnowAge_grain``): dry
growth by temperature, temperature gradient and density from a table, wet growth by the
liquid share (Brun 1989), new snow and refrozen water mixed in by mass.

KNOWN DIFFERENCES from CESM2: the tables are interpolated, so that the brightness and the
growth have a slope in the state (``table="nearest"`` takes the nearest entry as CESM2, and
drops the floor :data:`_GROWN_MIN_UM`); one kind of soot and one of dust instead of two and
four (:data:`_SOOT_OF`); thin layers keep their grains and soot (CESM2 has no layer in less than
1 cm of snow and takes it as fresh and clean); and one sign.  Where layers meet, CESM2
(SnowSnicarMod.F90:779) adds a source term of the direct beam that must be subtracted for
both streams to be continuous.  Its brightness has poles in the sun's height, from -3000 to
4600 in thin packs of unlike layers, against which it repeats a band with another closure or
sun height when a layer absorbs less than nothing.  With the right sign there are none and
nothing to repeat; on the 69,645 sunlit snow columns of its restarts of February to May 1979
the two differ by at most 2e-4.
"""

from __future__ import annotations

import functools
import math
from importlib.resources import files
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.smooth import decay_mean
from legoesm.timestepping.tridiagonal import thomas_solve

# --- SnowSnicarMod.F90, AerosolMod.F90 (CESM2.1) ---
RADIUS_MIN_UM, RADIUS_MAX_UM = 54.526, 1500.0     # fresh cold snow; oldest
RADIUS_FRESH_MAX_UM = 204.526                     # snow that falls at 0 C
RADIUS_REFROZEN_UM = 1000.0
_FRESH_COLD_K = 30.0                              # radius at its minimum this far below 0 C
_WET_GROWTH = 4.22e-13 * 1.0e18 / (4.0 * math.pi)  # Brun (1989) [um3 s-1]
_WET_SHARE_MAX = 0.1
# Soot and dust are carried as one kind each, made as in the snow north of 33 N of the
# original's 1979 (its restart files): 2/3 of the soot coated, dust nearly all of the third
# size.  Against its six kinds the brightness changes by 0.002 rms (none: 0.05 to 0.07).
_SOOT_OF = np.array([0.67, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
_DUST_OF = np.array([0.0, 0.0, 0.0, 0.0, 0.017, 0.0, 0.983, 0.0])
# Share of what is in the snow that meltwater carries along (scvng_fct_mlt_*)
_WASHED = np.array([0.20, 0.03, 0.20, 0.03, 0.02, 0.02, 0.01, 0.01])
SOOT_WASHED, DUST_WASHED = float(_SOOT_OF @ _WASHED), float(_DUST_OF @ _WASHED)
# Share of each near-infrared band in the light at the ground, direct and diffuse
_NIR_WEIGHTS = np.array([[0.49352158521175, 0.18099494230665, 0.12094898498813, 0.20453448749347],
                         [0.58581507618433, 0.20156903770812, 0.10917889346386, 0.10343699264369]])
_N_BANDS_WITH_SOOT = 3         # "aerosols can reap havoc on these absorptive bands": none in 4, 5
SPECIES = ("bcphil", "bcphob", "ocphil", "ocphob", "dust01", "dust02", "dust03", "dust04")
_SQRT3 = math.sqrt(3.0)
# First node and step of the growth table: temperature [K], its gradient [K/m], density [kg/m3]
_AGE_AXES = ((223.0, 5.0), (0.0, 10.0), (50.0, 50.0))
_S_PER_H = 3600.0
# Numerics: the lowest sun the solve sees; the least thickness of a layer [m] and the least
# cover; the least growth so far that the interpolated dry rate sees [um] (its slope at no
# growth goes up to 7e28 per hour, tau being as small as 1e-32 um in the table; this changes
# the radius by at most 3 um in the first hour and 0.5 um after 30 days)
_MU_MIN, _DZ_MIN_M, _GROWN_MIN_UM = 1.0e-3, 1.0e-6, 1.0


class SnowTables(NamedTuple):
    """Mie properties by (light, band, radius), of soot and dust by (species, band), and
    the growth parameters by (temperature, gradient, density)."""
    radius_0: float
    coalbedo: np.ndarray       # 1 - single-scattering albedo
    asymmetry: np.ndarray
    extinction: np.ndarray     # [m2/kg]
    soot_coalbedo: np.ndarray
    soot_asymmetry: np.ndarray
    soot_extinction: np.ndarray
    age_tau: np.ndarray        # [um]
    age_kappa: np.ndarray
    age_rate: np.ndarray       # [um/h]


@functools.lru_cache(maxsize=1)
def snow_tables() -> SnowTables:
    """CESM2's two snow tables (``lnd/clm2/snicardata``), as shipped with the package."""
    import netCDF4
    here = files("legoesm.land") / "data"
    with netCDF4.Dataset(str(here / "snicar_optics_5bnd_c090915.nc")) as o:
        ice = [np.stack([np.asarray(o[f"{v}_ice_{k}"][:], float) for k in ("drc", "dfs")])
               for v in ("ss_alb", "asm_prm", "ext_cff_mss")]
        soot = [np.stack([np.asarray(o[f"{v}_{s}"][:], float) for s in SPECIES])
                for v in ("ss_alb", "asm_prm", "ext_cff_mss")]
        radius_0 = float(o["radius_um"][0])
    with netCDF4.Dataset(str(here / "snicar_drdt_bst_fit_60_c070416.nc")) as a:
        age = [np.asarray(a[v][:], float) for v in ("tau", "kappa", "drdsdt0")]
    return SnowTables(radius_0, 1.0 - ice[0], *ice[1:], 1.0 - soot[0], *soot[1:], *age)


def soot_species(soot, dust):
    """``(..., 8)``: each of :data:`SPECIES` where the snow holds ``soot`` and ``dust``."""
    return soot[..., None] * jnp.asarray(_SOOT_OF, soot.dtype) \
        + dust[..., None] * jnp.asarray(_DUST_OF, dust.dtype)


def _at(x, n, table):
    """Lower index and weight of the upper neighbour on a unit grid of ``n`` nodes."""
    if table not in ("linear", "nearest"):
        raise ValueError(f"unknown table lookup {table!r}; expected 'linear' or 'nearest'")
    x = jnp.clip(x, 0.0, n - 1.0)
    if table == "nearest":
        x = jnp.floor(x + 0.5)
    i = jnp.clip(jnp.floor(x).astype(int), 0, n - 2)
    return i, x - i


def _between_decays(fast, slow, tau):
    """``(exp(-slow tau) - exp(-fast tau)) / (fast - slow)``, smooth through ``fast = slow``
    and the same with the two exchanged; one of the two forms at the tie, for its slope."""
    ordered = fast > slow
    return (tau * jnp.exp(-jnp.where(ordered, slow, fast) * tau)
            * decay_mean(jnp.where(ordered, fast - slow, slow - fast) * tau))


def snow_layer_albedo(water, radius, mu, ground, soot=None, table="linear", *, layers=False):
    """Brightness of the snow [-], shape ``(ncol, 2 bands, 2)``: visible and near infrared,
    for direct and for diffuse light.

    ``water``: ice + liquid of each layer, top first, per area of the cell (as CESM2, not of
    its covered part) [kg/m2] (ncol, n); ``radius`` [um] (ncol, n); ``mu``: cosine of the sun's zenith angle (ncol);
    ``ground``: brightness of the ground beneath (ncol, 2 bands); ``soot``: mass of each of
    :data:`SPECIES` per mass of snow [kg/kg] (ncol, n, 8), None = clean snow.

    ``layers``: also the shares of the light that each layer and, last, the ground beneath
    absorb, ``(ncol, 2, 2, n + 1)``; they and the brightness add up to one."""
    t = snow_tables()
    dtype = water.dtype
    i, w = _at(radius - t.radius_0, t.coalbedo.shape[-1], table)

    def ice(values):                                    # -> (2, 5, ncol, n)
        v = jnp.asarray(values, dtype)
        return v[..., i] * (1.0 - w) + v[..., i + 1] * w
    # per mass of snow, so that an empty layer lets all light through
    takes = ice(t.extinction)
    absorbs, forward = takes * ice(t.coalbedo), ice(t.asymmetry)
    scatters = takes - absorbs
    forward = forward * scatters
    if soot is not None:
        ext = np.where(np.arange(5) < _N_BANDS_WITH_SOOT, t.soot_extinction, 0.0)
        # (species, band) x (ncol, n, species) -> (band, ncol, n)
        def mixed(per_mass):
            return jnp.einsum("sb,cns->bcn", jnp.asarray(per_mass, dtype), soot)
        takes = takes + mixed(ext)
        absorbs = absorbs + mixed(ext * t.soot_coalbedo)
        scatters = scatters + mixed(ext * (1.0 - t.soot_coalbedo))
        forward = forward + mixed(ext * (1.0 - t.soot_coalbedo) * t.soot_asymmetry)
    g = forward / scatters
    coalb = absorbs / takes
    # Delta scaling
    kept = 1.0 - (1.0 - coalb) * g**2
    tau, coalb, g = kept * takes * water, coalb / kept, g / (1.0 + g)
    omega = 1.0 - coalb

    # Two-stream coefficients: Eddington in the visible, hemispheric mean beyond.  The
    # square root of gamma1^2 - gamma2^2 is written with the co-albedo (no cancellation).
    mu = jnp.clip(mu, _MU_MIN, 1.0)[:, None]
    visible = jnp.arange(5)[:, None, None] == 0
    gamma1 = jnp.where(visible, 0.25 * (7.0 - omega * (4.0 + 3.0 * g)),  # coeff-ok: Eddington closure
                       2.0 - omega * (1.0 + g))
    gamma2 = jnp.where(visible, -0.25 * (1.0 - omega * (4.0 - 3.0 * g)), omega * (1.0 - g))
    gamma3 = jnp.where(visible, 0.25 * (2.0 - 3.0 * g * mu), 0.5 * (1.0 - _SQRT3 * g * mu))
    lam = jnp.sqrt(jnp.where(visible, 3.0, 4.0) * coalb * (1.0 - omega * g))
    gamma4 = 1.0 - gamma3
    ratio = gamma2 / (gamma1 + lam)
    fade = jnp.exp(-lam * tau)
    e1, e2, e3, e4 = 1.0 + ratio * fade, 1.0 - ratio * fade, ratio + fade, ratio - fade

    direct = jnp.asarray([1.0, 0.0], dtype)[:, None, None, None]     # of (direct, diffuse) light
    above = jnp.cumsum(tau, axis=-1) - tau
    beam_top, beam_low = (direct * jnp.exp(-x / mu) for x in (above, above + tau))
    # What the beam adds to the two streams.  The usual form divides by lam^2 - 1/mu^2; this
    # one takes off the share of the fading free solution that leaves nothing downward at the
    # layer's top: the pole at lam = 1/mu is gone, what remains is the mean of a decay.
    source = omega / (lam * mu + 1.0)
    up_top = source * (gamma3 + ratio * gamma4) * beam_top
    down_low = (source * ((gamma1 + 1.0 / mu) * gamma4 + gamma2 * gamma3) * beam_top
                * _between_decays(lam, 1.0 / mu, tau))
    up_low = up_top * jnp.exp(-tau / mu) + ratio * down_low

    # Two unknowns per layer: rows 2k-1 and 2k join layers k-1 and k, the first row is the
    # snow's top, the last its ground
    a_g = jnp.stack([ground[:, 0]] + [ground[:, 1]] * 4)                # (5, ncol)
    o, u = (lambda x: x[..., :-1]), (lambda x: x[..., 1:])              # over, under
    rise, fall = u(up_top) - o(up_low), -o(down_low)
    odd = (o(e2) * o(e3) - o(e4) * o(e1), o(e1) * u(e1) - o(e3) * u(e3),
           o(e3) * u(e4) - o(e1) * u(e2), o(e3) * rise - o(e1) * fall)
    even = (u(e2) * o(e1) - o(e3) * u(e4), o(e2) * u(e2) - o(e4) * u(e4),
            u(e1) * u(e4) - u(e2) * u(e3), u(e2) * rise - u(e4) * fall)
    first = (jnp.zeros_like(tau[..., 0]), e1[..., 0], -e2[..., 0], 1.0 - direct[..., 0])
    last = (e1[..., -1] - a_g * e3[..., -1], e2[..., -1] - a_g * e4[..., -1],
            jnp.zeros_like(tau[..., 0]),
            a_g * beam_low[..., -1] - up_low[..., -1] + a_g * down_low[..., -1])

    def rows(f, ev, od, la):
        # even rows (k over k+1) come before odd ones: 1 | 2, 3 | 4, 5 | ... | 2n
        inner = jnp.stack([ev, od], axis=-1).reshape(ev.shape[:-1] + (-1,))
        return jnp.concatenate([jnp.broadcast_to(f, tau.shape[:-1])[..., None], inner,
                                jnp.broadcast_to(la, tau.shape[:-1])[..., None]], axis=-1)
    y = thomas_solve(*(rows(f, ev, od, la) for f, ev, od, la in zip(first, even, odd, last)))
    albedo = (y[..., 0] * (fade[..., 0] + ratio[..., 0])
              + y[..., 1] * (fade[..., 0] - ratio[..., 0]) + up_top[..., 0])   # (2, 5, ncol)
    weights = jnp.asarray(_NIR_WEIGHTS / _NIR_WEIGHTS.sum(1, keepdims=True), dtype)
    def by_band(x):                                     # (2, 5, ncol, ...) -> (ncol, 2 bands, 2, ...)
        w = weights.reshape(weights.shape + (1,) * (x.ndim - 2))
        return jnp.moveaxis(jnp.stack([x[:, 0], jnp.sum(w * x[:, 1:], axis=1)]), 2, 0)
    if not layers:
        return by_band(albedo)
    # net light upward at the snow's top and at the base of each layer
    net = jnp.concatenate([(albedo - 1.0)[..., None], y[..., 0::2] * (e1 - e3) + y[..., 1::2] * (e2 - e4)
                           + up_low - down_low - beam_low], axis=-1)
    return by_band(albedo), by_band(jnp.concatenate([jnp.diff(net, axis=-1), -net[..., -1:]], axis=-1))


def fresh_snow_radius(T_air):
    """Grain radius [um] of snow that falls at ``T_air`` [K]."""
    warm = jnp.clip((T_air - constants.T_freeze) / _FRESH_COLD_K + 1.0, 0.0, 1.0)
    return RADIUS_MIN_UM + (RADIUS_FRESH_MAX_UM - RADIUS_MIN_UM) * warm


def grown_radius(radius, T, T_ground, dz, dz_ground, cover, density, liquid_share, dt,
                 table="linear"):
    """Grain radius [um] of each layer after ``dt`` [s] of dry and wet growth.

    ``T`` [K], ``dz`` [m] (spread over the whole cell), ``density`` [kg/m3] and
    ``liquid_share`` of the layers (ncol, n), top first; ``cover``: the part of the cell
    they lie on, ``T_ground``, ``dz_ground``: the soil layer beneath (ncol).  As CLM5 does,
    the gradient divides by the thickness spread over the cell."""
    t = snow_tables()
    dz = jnp.maximum(dz, _DZ_MIN_M)
    lies = dz / jnp.maximum(cover, _DZ_MIN_M)[:, None]              # where the snow is
    T_all = jnp.concatenate([T, T_ground[:, None]], axis=-1)
    lies = jnp.concatenate([lies, jnp.broadcast_to(dz_ground, T_ground.shape)[:, None]], axis=-1)
    joint = ((T_all[:, 1:] * lies[:, :-1] + T_all[:, :-1] * lies[:, 1:])
             / (lies[:, :-1] + lies[:, 1:]))
    over = jnp.concatenate([T[:, :1], joint[:, :-1]], axis=-1)      # the top layer's own above
    gradient = jnp.abs(over - joint) / dz
    axes = [_at((x - first) / step, n, table)
            for x, (first, step), n in zip((T, gradient, density), _AGE_AXES, t.age_tau.shape)]
    grown = jnp.maximum(radius - RADIUS_MIN_UM, _GROWN_MIN_UM if table == "linear" else 0.0)
    rate = 0.0
    for corner in np.ndindex(2, 2, 2):          # the RATE is interpolated, not its parameters
        at = tuple(i + c for (i, _), c in zip(axes, corner))
        share = math.prod(w if c else 1.0 - w for (_, w), c in zip(axes, corner))
        tau, kappa, first = (jnp.asarray(v, T.dtype)[at] for v in (t.age_tau, t.age_kappa, t.age_rate))
        rate = rate + share * first * (tau / (grown + tau)) ** (1.0 / kappa)
    wet = _WET_GROWTH * jnp.minimum(liquid_share, _WET_SHARE_MAX) ** 3 / radius**2
    return jnp.clip(radius + rate * dt / _S_PER_H + wet * dt, RADIUS_MIN_UM, RADIUS_MAX_UM)
