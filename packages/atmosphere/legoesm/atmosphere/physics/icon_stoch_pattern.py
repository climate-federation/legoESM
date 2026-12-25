"""ICON spectral stochastic pattern generator: random maps for perturbed physics.

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/atm_phy_schemes/mo_stoch_pattern_generator.f90``
and ``src/shr_horizontal/mo_math_legendre.f90`` (SHTOOLS), compiled with gfortran 10.2 ``-O0
-ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_stoch_pattern_generator``, RULES.md there).
Line numbers below are in the first file unless they start with ``legendre``.

WHAT IT DOES.  A map is a sum of waves.  The amplitude of every wave is a random number with a memory
(first-order autoregressive process, Palmer et al. 2009, eqs. 17-19), with a prescribed length scale,
time scale and variance; several scales can be added in one map.  On the globe the waves are spherical
harmonics; in a limited area they may be double Fourier modes (Berner et al. 2015, eq. A4).  ICON
multiplies the convective mass flux at cloud base and the wave-drag tendencies by ``1 + map``, the map
cut at +-0.5; that cut belongs to the users of the map, not to this module.  Off by default in ICON.

USE.  ``setup`` (static), ``spectrum`` and ``basis`` are made once; ``init`` once; then every step::

    carry = icon_stoch_pattern_step(setup, spectrum, carry, uniforms)
    pattern = icon_stoch_pattern_synthesis(setup, basis, carry, pattern)

``uniforms`` are float32 random numbers in [0, 1), shape ``[n_patterns, icon_stoch_pattern_draws(setup)]``;
the caller draws them (ICON uses the compiler's generator, which cannot be reproduced).  Within a pattern
they are used scale by scale: ``nlen`` numbers for the real, then ``nlen`` for the imaginary parts, neighbours
forming the pairs of Box and Muller.  Another type is refused, because a double just below 1 rounds to 1; with
x64 off JAX itself rounds doubles on the way into a jitted function, where that cannot be seen any more.
The coefficients describe the whole domain: in a run on several processes every process needs the same uniforms
(in ICON all have the same seed).

MEMORY.  ``basis`` holds the Legendre functions of all degrees up to the last wave number at every cell, 8 bytes *
(nend + 1) * (nend + 2) / 2 per cell with x64: 5 kB for ICON's default band (nend 34), 253 kB for nend 250.  ICON
computes them again, cell by cell, for every map.

HARD LIMIT.  ``config._replace(**ICON_STOCH_PATTERN_HARD_LIMIT)`` is ICON's arithmetic and evaluation order.
It equals the compiled routines bit for bit on the banked call sequences when ``exp`` / ``log`` / ``sin`` /
``cos`` are glibc's and XLA runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`` (NaN
compared by position; numbers below 1.18e-38 as under KNOWN DIFFERENCES).  With XLA's own functions and
default flags the last bits differ: coefficients by at most 2.0e-7, maps by at most 1.1e-7 of the largest
value of their array.  What ICON computes in single precision (spectrum, coefficients, normals, sines and
cosines) is float32 here; what it computes in double (sum over the modes, Legendre functions, the exponential
of a step's correlation before it is rounded) is JAX's default float.  ICON's precision therefore needs x64
enabled; without it these parts are single too and nothing warns (banked maps: at most 2.4e-6 of the largest
value from ICON's).

KNOWN LIMITS, kept from ICON (RULES.md, Q1-Q12):

* the realised variance is far below ``variance``: with spherical harmonics it is ``variance / (8 pi)`` times
  the share of the spectrum inside the band;
* the Legendre argument is ``latitude * 2 / pi``, not ``sin(latitude)`` (:479);
* the step interval ``nstep`` uses the smallest of all FIVE time scales, places not given count as 0
  (:176), so it is 1 unless five scales are given;
* with spherical harmonics more numbers are drawn than used (``nlen``, :256);
* a time scale of more than 3.4e7 intervals ``nstep * dtime`` gives a correlation of 1 in single precision: the
  amplitudes are 0 and the coefficients NaN.  With spherical harmonics the band then has no dominant wave number and
  starts at 1; a mode count of 1 leaves it empty, and the map is 0;
* the Fourier sum leaves out a mode unless its real or its imaginary part is larger than +1e-16: no
  absolute value, so a mode with two negative parts is dropped (:464).

KNOWN DIFFERENCES of the default from ICON (CLAUDE.md RULE 5; RULES.md, stage C):

* ICON adds a Fourier mode if its real or its imaginary part exceeds 1e-16, so the map jumps by the whole other
  part when one part passes that limit while the other is negative.  Here the mode is multiplied by a weight that
  rises from 0 at the limit to 1 over ``comparison_rel_width`` (0.01) times the modulus of the coefficient (1e-32
  added under the root).  A mode that ICON leaves out stays left out; about 0.3 % of the modes (2 * 0.01 / (2 pi))
  get a smaller weight.  Three of the 17 banked Fourier maps (14 syntheses) differ, by at most 8.4e-3 of the largest
  value (2.2e-3 without the case whose coefficients are near 1e-16).  Spherical harmonics have no such test.  Width 0 is ICON.
* A first uniform of a pair below ``uniform_floor`` = 2**-24 counts as that number, the smallest but 0 of ICON's
  generator, so of ICON's numbers and of ``jax.random.uniform``'s only a 0 changes.  Floor 0 is ICON: infinite or NaN normals, which stay in the coefficients for the rest of the run.
* A coefficient that is not finite makes the Fourier map NaN or infinite; ICON leaves out a mode whose two parts are NaN.

KNOWN DIFFERENCE at every setting.  XLA's CPU backend sets single-precision numbers below 1.18e-38 to zero,
ICON keeps them.  Where a length scale is so long that coefficients get that small, they are 0 here; the banked
maps do not change.  When even the longest wave gets that small, the spectrum cannot be normalised and the
coefficients are not finite: here for length scales above 9.35 Earth radii (Fourier modes: above 1.86 times
the doubled shorter side of the box), in ICON above 10.2 (2.03).

NOT PORTED.  The compiler's random numbers and their seed, the search for the limits of the domain
(``box`` is an input), the messages, the NEC library, and ICON's cell range (every given cell is computed).
"""
from __future__ import annotations

import math
import operator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.core.smooth import stable_div, step_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON NWP (release-2026.10 mo_stoch_pattern_generator) spectral stochastic pattern generator: smooth random maps with "
        "prescribed length scale, time scale and variance, first-order autoregressive in time, for perturbed physics.  "
        "Differentiable in coefficients, variances, length and time scales; coordinates, band of modes and step interval are static."
    ),
    "inputs": {
        "uniforms": "1 (float32 random numbers in [0, 1))", "lat": "rad", "lon": "rad", "dtime": "s", "box": "rad",
        "length_scale_m": "m", "time_scale_s": "s", "variance": "1",
    },
    "outputs": {"pattern": "1 (map; ICON's users multiply by 1 + pattern, cut at +-0.5)", "carry.real, carry.imag": "1"},
    "sign_convention": "A multiplier's deviation from 1: positive strengthens the perturbed tendency. No flux, no tendency, no budget here.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_stoch_pattern_generator.f90, mo_math_legendre.f90 (SHTOOLS PlmON); Palmer et al. "
        "(2009) eqs. 17-19; Berner et al. (2015) eq. A4; Box and Muller (1958); Holmes and Featherstone (2002)"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_stoch_pattern_oracle.py: bitwise vs the compiled oracle at the hard limit (gfortran 10.2 -O0; glibc "
        "exp/log/sin/cos, XLA ISA SSE4_2, algsimp off); the sum of the squared coefficients is proportional to the variance.  "
        "test_icon_stoch_pattern_smooth.py: RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconStochPatternConfig": {
        "scheme_key": "atm.stochastic.IconStochPatternConfig",
        "params": {},                 # the scales are tuples, one entry per scale, which this spec does not cover (vote C9)
        "excluded": {
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "uniform_floor": "numerics: smallest uniform random number, 0 = ICON",
        },
    },
}

_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc's exp / log / sin / cos (single and double)
_log = jnp.log
_sin = jnp.sin
_cos = jnp.cos

# --- parameters of mo_stoch_pattern_generator.f90 ---
_N_MAX = 250                              # nmaxwave (:66): largest wave number
_MAX_SCALES = 5                           # smax (:67)
_NSTEP_MAX = 10                           # :176
_STEPS_PER_TIME_SCALE = 4.0               # :176
_SKIP_THRESHOLD = np.float32(1.0e-16)     # :464
_PI1 = np.float32(math.pi)                # pi1, pi2, pi4, pi8 (:89-92)
_PI2 = _PI1 * np.float32(2.0)
_PI4 = _PI1 * np.float32(4.0)
_PI8 = _PI1 * np.float32(8.0)
_RPI_2 = 2.0 / math.pi                    # rpi_2 of mo_math_constants
# --- mo_math_legendre.f90 ---
_SCALE = 1.0e-280                         # scalef (legendre:173)
_SQRT_4PI = math.sqrt(4.0 * math.pi)      # sqr4pi (legendre:44)


class IconStochPatternConfig(NamedTuple):
    """Namelist ``spg_*`` (mo_nwp_phy_nml.f90:257-268) with ICON's defaults.  Each list holds one entry per
    scale; as in ICON it has five places, and places not given are 0."""

    n_patterns: int                              # spg_num (no default: ICON's 0 means the generator is off)
    length_scale_m: tuple = (1.0e6,)             # spg_length_scale [m]
    time_scale_s: tuple = (3600.0,)              # spg_time_scale [s]
    variance: tuple = (1.0,)                     # spg_variance [-]
    n_modes: tuple = (50,)                       # spg_spec_modes: width of the band; 0: a third of the dominant wave number to 250 (not for Fourier modes)
    fourier: bool = True                         # spg_fourier_modes: used in a limited area only
    # --- not in ICON; 0 = ICON (ICON_STOCH_PATTERN_HARD_LIMIT) ---
    comparison_rel_width: float = 0.01           # Fourier modes left out: C1 step over this fraction of the mode's modulus
    uniform_floor: float = 2.0**-24              # smallest first uniform of a pair, the smallest non-zero one of ICON's generator


ICON_STOCH_PATTERN_HARD_LIMIT = {"comparison_rel_width": 0.0, "uniform_floor": 0.0}   # config._replace(**this): ICON


class IconStochPatternSetup(NamedTuple):
    """Static: Python numbers only, so it can be a static argument of ``jax.jit``."""

    fourier: bool
    n_patterns: int
    dtime_s: float                # time step of the calls
    nstep: int                    # the generator runs every nstep-th call
    nstart: tuple                 # per scale: first and last wave number, random normals per part
    nend: tuple
    nlen: tuple
    reference_length_m: float     # dlength
    box: tuple | None             # Fourier [rad]: southern and western limit (ICON's lat_ctr, lon_ctr), lat_len, lon_len
    comparison_rel_width: float
    uniform_floor: float


class IconStochPatternSpectrum(NamedTuple):
    """float32 ``[mode]``."""

    phi: jax.Array                # correlation over one generator step
    amplitude: jax.Array          # sigma(n) or gcoeff(m, n)
    first: jax.Array              # amplitude of the first draw: amplitude / sqrt(1 - phi**2)


class IconStochPatternCarry(NamedTuple):
    """ICON's module state."""

    real: jax.Array               # [pattern, mode] rcoeff
    imag: jax.Array
    ntime: jax.Array              # calls of the step


class IconStochPatternBasis(NamedTuple):
    """Waves at the cells; first axis: wave number, or (n, m) for the Legendre functions."""

    cos_lon: jax.Array
    sin_lon: jax.Array
    cos_lat: jax.Array | None     # Fourier
    sin_lat: jax.Array | None
    legendre: jax.Array | None    # spherical harmonics


class _Modes(NamedTuple):
    """The stored modes in ICON's loop order (scale, n, m), numpy integers."""

    scale: np.ndarray
    n: np.ndarray
    m: np.ndarray


def _bands(setup):
    return zip(setup.nstart, setup.nend, setup.nlen, strict=True)


def _modes(setup):
    rows = [(scale, n, m) for scale, (first, last, _) in enumerate(_bands(setup))
            for n in range(first, last + 1)
            for m in (range(first, last + 1) if setup.fourier else range(n + 1))]
    return _Modes(*np.array(rows, dtype=np.int32).reshape(-1, len(_Modes._fields)).T)


def _sp(x):
    return jnp.asarray(x, jnp.float32)


def _wp(x):
    return jnp.asarray(x, jnp.result_type(float))


def _ordered_sum(x):
    return jax.lax.scan(lambda total, v: (total + v, None), jnp.zeros((), x.dtype), x)[0]


def _scale_parameters(config, j, dtime, nstep, reference_length_m):
    """kappaT, tau_spg, phi of scale ``j`` (:193-198)."""
    ratio = _wp(config.length_scale_m[j]) / reference_length_m
    kappa = _sp(ratio * ratio) * _sp(0.5)
    tau = _sp(config.time_scale_s[j])
    return kappa, tau, _exp(-(_sp(dtime) / tau * nstep))


def _degree_spectrum(kappa, variance, phi):
    """sigma_n for n = 1 .. 250, Palmer et al. (2009) eqs. 17 and 18 (:223-230)."""
    n = jnp.arange(1, _N_MAX + 1, dtype=jnp.float32)
    total = _ordered_sum((2 * n + 1) * _exp(-(kappa * n * (n + 1))))
    fzero = jnp.sqrt(stable_div(_sp(variance) * (1 - phi * phi), 2 * total))
    return fzero * _exp(-(kappa * n * (n + 1) / 2))


def _fourier_spectrum(kappa, variance, phi, nend):
    """g(n, m) for n, m = 1 .. nend, m fastest, Berner et al. (2015) eq. A4 (:210-218, :305)."""
    square = np.arange(1, nend + 1) ** 2
    k2 = _sp((square[:, None] + square).reshape(-1))
    total = _ordered_sum(_exp(-(_PI8 * kappa * k2)))
    fzero = jnp.sqrt(stable_div(_sp(variance) * (1 - phi * phi), 8 * total * _PI2 * _PI2))
    return fzero * _exp(-(_PI4 * kappa * k2))


def icon_stoch_pattern_setup(config, dtime, *, limited_area=False, box=None):
    """Scales, step interval and band of modes (``stochastic_pattern_init``, :131-256); static.

    ``dtime`` [s] is the time step of the calls, ``box`` = (lat_min, lat_max, lon_min, lon_max) [rad] of the
    domain, needed for Fourier modes.  All values must be concrete numbers.
    """
    lists = (config.length_scale_m, config.time_scale_s, config.variance, config.n_modes)
    if not 1 <= config.n_patterns <= _MAX_SCALES:
        raise ValueError(f"n_patterns must be 1 to {_MAX_SCALES}, got {config.n_patterns}")
    if any(len(x) > _MAX_SCALES for x in lists):
        raise ValueError(f"at most {_MAX_SCALES} scales")
    ramp, floor = config.comparison_rel_width, config.uniform_floor
    validate_smoothing_width("IconStochPatternConfig.comparison_rel_width", ramp)
    if ramp >= 1.0:                                     # no mode would have its full weight
        raise ValueError(f"IconStochPatternConfig.comparison_rel_width must be < 1, got {ramp!r}")
    if not (floor == 0 or np.finfo(np.float32).tiny <= np.float32(floor) < 1.0):
        raise ValueError(f"IconStochPatternConfig.uniform_floor must be 0 or a float32 number below 1, got {floor!r}")
    dtime = float(dtime)                                # Python numbers: ICON works in double here
    length, time, variance = ([float(v) for v in x] + [0.0] * (_MAX_SCALES - len(x)) for x in lists[:3])
    n_modes = [operator.index(v) for v in config.n_modes] + [0] * (_MAX_SCALES - len(config.n_modes))
    n_scales = sum(x > 0 for x in length[:config.n_patterns])                                      # :132
    used = [j < n_scales for j in range(_MAX_SCALES)]
    if not (n_scales and all(x > 0 for x in length[:n_scales]) and [x > 0 for x in time] == [x > 0 for x in variance] == used):
        raise ValueError(f"the first n_patterns length scales {length[:config.n_patterns]} give {n_scales} scales: there must "
                         f"be at least one, and exactly the first {n_scales} length scales, time scales {time} and variances "
                         f"{variance} must be positive")
    fourier = bool(limited_area and config.fourier)
    if fourier:
        if box is None:
            raise ValueError("Fourier modes need box = (lat_min, lat_max, lon_min, lon_max)")
        if min(n_modes[:n_scales]) <= 0:
            raise ValueError("Fourier modes need a positive number of modes for every scale")
        lat_min, lat_max, lon_min, lon_max = map(float, box)
        lat_len, lon_len = 2.0 * (lat_max - lat_min), 2.0 * (lon_max - lon_min)
        box = (lat_min, lon_min, lat_len, lon_len)
        reference_length_m = constants.R_earth * min(lat_len, lon_len)
    else:
        box, reference_length_m = None, constants.R_earth
    nstep = max(min(int(min(time) / (_STEPS_PER_TIME_SCALE * dtime)), _NSTEP_MAX), 1)
    nstart, nend, nlen = [], [], []
    for j, width in enumerate(n_modes[:n_scales]):
        if fourier:
            first, last = 1, width
            length = (last - first + 1) * (last - first + 1)
        else:
            with jax.ensure_compile_time_eval():
                kappa, _, phi = _scale_parameters(config, j, dtime, nstep, reference_length_m)
                sigma = np.asarray(_degree_spectrum(kappa, config.variance[j], phi))
            weight = np.arange(1, _N_MAX + 1, dtype=np.float32) * sigma
            peak = int(np.argmax(weight)) + 1 if np.any(weight > 0) else 0     # dominant wave number (:233-241)
            first, last = (peak - width // 2, peak + width // 2) if width > 0 else (peak // 3, _N_MAX)
            first, last = max(first, 1), min(last, _N_MAX)
            length = last * (last + 3) // 2 - (first - 3) * first // 2 + 1
        nstart.append(first)
        nend.append(last)
        nlen.append(length)
    return IconStochPatternSetup(fourier, config.n_patterns, dtime, nstep, tuple(nstart), tuple(nend), tuple(nlen),
                                 reference_length_m, box, float(ramp), float(floor))


def icon_stoch_pattern_draws(setup):
    """Uniform random numbers per pattern and drawing call: 2 * nlen for each scale."""
    return 2 * sum(setup.nlen)


def icon_stoch_pattern_spectrum(setup, config):
    """Amplitudes and correlations.  Length scales, time scales and variances may be traced, for example to
    differentiate with respect to them; the band and the step interval stay those of ``setup``."""
    phis, amplitudes, firsts = [], [], []
    for j, (first, last, _) in enumerate(_bands(setup)):
        kappa, tau, phi = _scale_parameters(config, j, setup.dtime_s, setup.nstep, setup.reference_length_m)
        if setup.fourier:
            amplitude = _fourier_spectrum(kappa, config.variance[j], phi, last)
        else:
            degree = _degree_spectrum(kappa, config.variance[j], phi)
            rows = (jnp.broadcast_to(degree[n - 1], n + 1) for n in range(first, last + 1))
            amplitude = jnp.concatenate([degree[:0], *rows])               # the band may be empty (:244, :255)
        phi_step = _sp(_exp(-(_wp(setup.dtime_s) / _wp(tau) * setup.nstep)))       # :386: in double, then rounded
        phis.append(jnp.broadcast_to(phi_step, amplitude.shape))
        amplitudes.append(amplitude)
        firsts.append(1 / jnp.sqrt(1 - phi * phi) * amplitude)             # :308, :320
    return IconStochPatternSpectrum(*map(jnp.concatenate, (phis, amplitudes, firsts)))


def icon_box_muller(uniforms, floor):
    """Normals from uniforms, pairs of neighbours along the last axis (``random_normal_bm``, :569-583).  The first
    number of a pair is raised to ``floor``; 0 is ICON, where a 0 gives infinite or NaN normals."""
    dtype = getattr(uniforms, "dtype", type(uniforms))
    if dtype != np.float32:                             # rounding a double could give 1, which ICON's stream excludes
        raise ValueError(f"the uniforms must be a float32 array, got {dtype}")
    uniforms = jnp.asarray(uniforms)
    if uniforms.shape[-1] % 2:
        raise ValueError(f"Box-Muller needs an even number of uniforms, got {uniforms.shape[-1]}")
    first, second = uniforms[..., 0::2], uniforms[..., 1::2]
    if floor > 0.0:
        first = jnp.maximum(first, _sp(floor))            # a random number, not state: no smoothing
    radius, angle = jnp.sqrt(-2 * _log(first)), _PI2 * second
    return jnp.stack([radius * _cos(angle), radius * _sin(angle)], axis=-1).reshape(uniforms.shape)


def _normals(setup, uniforms):
    """Real and imaginary normals ``[pattern, mode]`` (``get_complex_random_normals``, :536-546): per scale
    ``nlen`` real, then ``nlen`` imaginary parts, of which the modes take the first ones."""
    shape = (setup.n_patterns, icon_stoch_pattern_draws(setup))
    if jnp.shape(uniforms) != shape:
        raise ValueError(f"uniforms must have shape {shape}, got {jnp.shape(uniforms)}")
    normals = icon_box_muller(uniforms, setup.uniform_floor)
    real, imag, start = [], [], 0
    for first, last, nlen in _bands(setup):               # slices: a gather here crashes XLA without algsimp
        used = (last - first + 1) ** 2 if setup.fourier else sum(range(first + 1, last + 2))
        real.append(normals[:, start:start + used])
        imag.append(normals[:, start + nlen:start + nlen + used])
        start += 2 * nlen
    return jnp.concatenate(real, axis=1), jnp.concatenate(imag, axis=1)


def _times(r, real, imag):
    """Real times complex as gfortran forms it: (r + 0i) * (real + i imag)."""
    return r * real - 0.0 * imag, r * imag + 0.0 * real


def icon_stoch_pattern_init(setup, spectrum, uniforms, ntime=0):
    """First coefficients (:288-331).  A second init in one run keeps the counter: pass ``carry.ntime``."""
    real, imag = _times(spectrum.first, *_normals(setup, uniforms))
    return IconStochPatternCarry(real, imag, jnp.asarray(ntime, jnp.int32))


def icon_stoch_pattern_step(setup, spectrum, carry, uniforms):
    """One call of ``stochastic_pattern_step`` (:366-412).  Every ``nstep``-th call draws; the uniforms of
    the other calls are not used."""
    ntime = carry.ntime + 1

    def advance():
        old = _times(spectrum.phi, carry.real, carry.imag)
        new = _times(spectrum.amplitude, *_normals(setup, uniforms))
        return old[0] + new[0], old[1] + new[1]

    real, imag = jax.lax.cond(ntime % setup.nstep == 0, advance, lambda: (carry.real, carry.imag))
    return IconStochPatternCarry(real, imag, ntime)


def icon_plm_index(degree, order):
    """Place of (degree, order) in the packed triangle, from 0 (``PlmIndex`` counts from 1)."""
    return degree * (degree + 1) // 2 + order


def icon_plmon(lmax, z, csphase=1, cnorm=0):
    """Orthonormal associated Legendre functions up to degree ``lmax`` at ``z`` (``PlmON``, legendre:48-277).

    Returns float64 ``[icon_plm_index(lmax, lmax) + 1, *z.shape]``.  Recursion of Holmes and Featherstone (2002),
    scaled by 1e-280 against underflow near the poles.  numpy: ``z`` depends on the grid only.
    ``csphase`` -1 includes the factor (-1)**m, ``cnorm`` 1 is the complex normalisation.
    """
    z = np.asarray(z, dtype=np.float64)
    if lmax < 0:
        raise ValueError(f"lmax must not be negative, got {lmax}")
    if not np.all(np.abs(z) <= 1.0):
        raise ValueError("the argument of the Legendre functions must lie in [-1, 1]")
    if csphase not in (1, -1):
        raise ValueError(f"csphase must be 1 or -1, got {csphase}")
    if cnorm not in (0, 1):
        raise ValueError(f"cnorm must be 0 or 1, got {cnorm}")
    p = np.empty((icon_plm_index(lmax, lmax) + 1, *z.shape))
    sqr = np.sqrt(np.arange(2 * lmax + 2, dtype=np.float64))

    pm2 = np.full(z.shape, 1.0 / _SQRT_4PI)
    p[0] = pm2
    if lmax == 0:
        return p
    pm1 = sqr[3] * z / _SQRT_4PI
    p[1] = pm1
    for n in range(2, lmax + 1):
        f1 = sqr[2 * n - 1] * sqr[2 * n + 1] / n
        f2 = (n - 1) * sqr[2 * n + 1] / sqr[2 * n - 3] / n
        pm2, pm1 = pm1, f1 * z * pm1 - f2 * pm2
        p[icon_plm_index(n, 0)] = pm1

    pmm = _SCALE / _SQRT_4PI if cnorm == 1 else sqr[2] * _SCALE / _SQRT_4PI
    rescale, u = 1.0 / _SCALE, np.sqrt((1.0 - z) * (1.0 + z))
    for m in range(1, lmax + 1):
        rescale = rescale * u
        pmm = csphase * pmm * sqr[2 * m + 1] / sqr[2 * m]
        p[icon_plm_index(m, m)] = pmm * rescale
        if m == lmax:
            break
        pm2, pm1 = pmm, z * sqr[2 * m + 3] * pmm
        p[icon_plm_index(m + 1, m)] = pm1 * rescale
        for n in range(m + 2, lmax + 1):
            f1 = sqr[2 * n + 1] * sqr[2 * n - 1] / sqr[n + m] / sqr[n - m]
            f2 = sqr[2 * n + 1] * sqr[n - m - 1] * sqr[n + m - 1] / sqr[2 * n - 3] / sqr[n + m] / sqr[n - m]
            pm2, pm1 = pm1, z * f1 * pm1 - f2 * pm2
            p[icon_plm_index(n, m)] = pm1 * rescale
    return p


def icon_stoch_pattern_basis(setup, lat, lon):
    """Waves at cells with latitude and longitude ``lat``, ``lon`` [rad] (:455-456, :479-480, and the sines and
    cosines of :466-467, :517-518).  Coordinates must be concrete and, as in ICON, double precision: pi / 2 rounded to
    float32 lies beyond the pole, which the Legendre functions refuse."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    if lat.shape != lon.shape:
        raise ValueError(f"lat and lon must have one shape, got {lat.shape} and {lon.shape}")
    nmax = max(setup.nend)
    wave = jnp.arange(nmax + 1, dtype=jnp.float32).reshape((-1,) + (1,) * lat.ndim)
    if setup.fourier:
        lat_ctr, lon_ctr, lat_len, lon_len = setup.box
        x_lat = wave * (_PI2 * _sp((lat - lat_ctr) / lat_len))
        x_lon = wave * (_PI2 * _sp((lon - lon_ctr) / lon_len))
        return IconStochPatternBasis(_cos(x_lon), _sin(x_lon), _cos(x_lat), _sin(x_lat), None)
    x_lon = wave * _sp(lon)
    return IconStochPatternBasis(_cos(x_lon), _sin(x_lon), None, None, _wp(icon_plmon(nmax, lat * _RPI_2)))


def _skip_weight(real, imag, width):
    """Smooth ``real > 1e-16 .OR. imag > 1e-16`` (:464, module docstring): one-sided steps, exactly 0 where both tests fail."""
    size = jnp.sqrt(real * real + imag * imag + _SKIP_THRESHOLD * _SKIP_THRESHOLD)
    a, b = (step_rel(x - _SKIP_THRESHOLD, size, width) for x in (real, imag))
    return a + (1 - a) * b               # not 1 - (1 - a) * (1 - b), which loses small weights in single precision


def icon_stoch_pattern_synthesis(setup, basis, carry, pattern):
    """Maps ``[n_patterns, *cells]`` from the coefficients (``stochastic_pattern_generator``, :418-532).

    Computed on every ``nstep``-th call; on the others the values of ``pattern`` are returned.  JAX's default
    float; the sum runs over the modes in ICON's order.
    """
    modes = _modes(setup)
    pattern = _wp(pattern)
    shape = (setup.n_patterns, *basis.cos_lon.shape[1:])
    if pattern.shape != shape:
        raise ValueError(f"pattern must have shape {shape}, got {pattern.shape}")
    if not carry.real.shape == carry.imag.shape == (setup.n_patterns, modes.n.size):
        raise ValueError(f"the coefficients must have shape {(setup.n_patterns, modes.n.size)}, "
                         f"got {carry.real.shape} and {carry.imag.shape}")

    def add_mode(total, mode):
        n, m, real, imag = mode
        real, imag = (x.reshape((-1,) + (1,) * (len(shape) - 1)) for x in (real, imag))
        if setup.fourier:
            wave = (real * basis.cos_lon[m] * basis.cos_lat[n]
                    - imag * basis.sin_lon[m] * basis.sin_lat[n])
            if setup.comparison_rel_width == 0:
                return jnp.where((real > _SKIP_THRESHOLD) | (imag > _SKIP_THRESHOLD), total + _wp(wave), total), None
            # no mask: a coefficient that is not finite shows in the map whatever its weight
            return total + _wp(_skip_weight(real, imag, setup.comparison_rel_width) * wave), None
        wave = real * basis.cos_lon[m] - imag * basis.sin_lon[m]
        return total + basis.legendre[icon_plm_index(n, m)] * _wp(wave), None

    def compute():
        return jax.lax.scan(add_mode, jnp.zeros_like(pattern), (modes.n, modes.m, carry.real.T, carry.imag.T))[0]

    return jax.lax.cond(carry.ntime % setup.nstep == 0, compute, lambda: pattern)
