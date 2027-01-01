# Derived from ICON4Py (https://github.com/C2SM/icon4py)
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss. All rights reserved.
# Used under the BSD-3-Clause license; the full notice, conditions and
# disclaimer are in ICON4PY_LICENSE in this directory.
"""ICON tracer transport (pure JAX port of icon4py ``tracer_advection``).

ICON ``mo_advection_stepping`` with the configuration icon4py implements:

* horizontal: 2nd-order Miura (``ihadv_tracer = 2``) -- linear least-squares
  reconstruction (SVD pseudo-inverse over the 3 edge neighbours,
  ``lsq_wgt_exp = 2``) evaluated at the barycentre of the backward trajectory
  of the edge, times the substep-averaged dycore mass flux ``mass_flx_me``;
  positive-definite flux limiter (``itype_hlimit = 4``);
* vertical: PPM (``ivadv_tracer = 3``, "ppm4gpu" form: integer + fractional
  Courant number, up to 4 fully swept cells) with the semi-monotonic limiter
  (``itype_vlimit = 1``) and no-flux top / bottom;
* Godunov (Marchuk) splitting whose order alternates every step; the
  intermediate air mass is built from the same dycore fluxes
  (``apply_density_increment``), so ``airmass_new = rho_new * dz`` closes the
  continuity equation and a constant mixing ratio is kept to round-off.  A
  non-positive intermediate mass fails the step (strict path,
  :func:`advect_tracers`; icon4py has no guard).

Positivity (legoESM addition, ``vertical_positivity``): each cell's PPM
parabola is scaled about its mean (Zhang & Shu 2010) so it is non-negative
on the cell, at every RULE 5 width; the smoothed semi-monotone limiter alone
let q go negative (q = [1, 0, 1e-4], downward transfer 0.1: -2.34e-6).
Identity wherever ICON's parabola is already non-negative (outside the band).

Tracer mass ``sum(area * q * rho dz)`` is conserved to round-off (flux form,
antisymmetric ``geofac_div * area``, zero boundary fluxes).

RULE 5 (traced switches): the upwind side of the reconstruction and of the
limiter's outflow selection use the dycore's ``upwind_width``; the limiter's
``min(1, .)`` and the PPM slope / parabola limiters use ``limiter_width``
(0 = reference).  The Courant-number integer split (``floor``) is kept exact:
the swept flux is continuous across integer Courant numbers, and it is a
static-shape selection.  KNOWN DIFFERENCES: the semi-monotonicity of PPM
holds at width 0; at the smooth default the semi-monotone limiter alone can
undershoot, and the positivity scaling (``vertical_positivity``, not in ICON)
keeps q >= 0 at every width; it changes ICON's parabola only where that
parabola dips below zero on the cell, or within the band (see
``docs/icon_nh.md``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core import operators_icon as op
from legoesm.core import positive_definite as pd
from legoesm.core.smooth import smooth_min_c1, smoothstep_cubic, validate_smoothing_width

#: ICON lsq_lin_set (mo_interpol_config): linear fit, 3 neighbours, weights 1/d^2
LSQ_WGT_EXP = 2
#: icon4py ppm4gpu handles at most 4 fully swept cells and silently truncates
#: beyond (the air-mass update keeps the full flux, so q is no longer kept);
#: legoESM sweeps the whole column instead (identical for Courant < 5).
def _max_sweep(nlev: int) -> int:
    return max(1, nlev - 1)
_WP_EPS = float(np.finfo(np.float64).eps)

#: Working precision of the tracer transport (ICON ``wp``): ICON runs
#: ``mo_advection_*`` in double even in its mixed-precision (``vp`` = single)
#: builds.  Fixed, not the precision policy's accumulate role, whose fp32
#: default would keep the float32 cancellations of the vertical PPM flux
#: (codex r6-r10: a nearly drained layer's q -> -8, a constant tracer -> -0.5).
#: The transport promotes its inputs to this dtype and casts q back to the
#: storage dtype once (:func:`advect_tracers`); needs ``jax_enable_x64``.
TRANSPORT_DTYPE = jnp.float64


#: Drained-layer refusal (user decision 2026-12-13; threshold voted, see
#: docs/icon_nh.md): the step is refused when a layer the sweeps divide by
#: keeps less than this fraction of its column's mean layer air mass.  The
#: vertical PPM flux (icon4py ``_compute_numerical_flux`` /
#: ``_compute_ppm4gpu_integer_flux``) cancels to O(ulp) of the donor masses
#: there, an O(1) relative error in q (fp64: q -> -0.125 at 2^-52, codex r11).
#: A refusal, never a fixer: an admissible step is untouched.
DRAINED_LAYER_RTOL = 1e-12


def _wp(x):
    return jnp.asarray(x).astype(TRANSPORT_DTYPE)


class ICONTracerConfig(NamedTuple):
    """Tracer transport options (ICON defaults, the set icon4py implements)."""

    horizontal: str = "miura"            # ihadv_tracer = 2
    horizontal_limiter: str = "positive_definite"   # itype_hlimit = 4
    vertical: str = "ppm"                # ivadv_tracer = 3
    vertical_limiter: str = "semi_monotonic"        # itype_vlimit = 1
    # legoESM addition (vote 2026-12-02, codex B / author B): Zhang-Shu
    # positivity-preserving scaling of each cell's PPM parabola after the
    # semi-monotone limiter (cell mean kept; identity where the parabola is
    # already >= 0).  "none" = ICON.  See ``_positive_parabola``.
    vertical_positivity: str = "parabola_scaling"
    # ICON itype_vlimit = 3 (IFLUXL_VPD, vflx_limiter_pd, exact min) applied
    # after the PPM flux, via the shared legoesm.core.positive_definite (same
    # switch name for every dycore's tracer config).  Default off = ICON's
    # namelist default itype_vlimit = 1 (vote r13 A/A/A).
    positive_definite_limiter: bool = False
    upwind_width: float = 1e-3           # [m/s] RULE 5 (same as the dycore)
    limiter_width: float = 1e-3          # [-]   RULE 5 (ratios / mixing-ratio units)


def validate_tracer_config(cfg: ICONTracerConfig) -> None:
    if cfg.horizontal != "miura":
        raise ValueError(f"horizontal tracer scheme {cfg.horizontal!r}: only 'miura'")
    if cfg.horizontal_limiter not in ("positive_definite", "none"):
        raise ValueError(f"horizontal_limiter {cfg.horizontal_limiter!r}")
    if cfg.vertical != "ppm":
        raise ValueError(f"vertical tracer scheme {cfg.vertical!r}: only 'ppm'")
    if cfg.vertical_limiter not in ("semi_monotonic", "none"):
        raise ValueError(f"vertical_limiter {cfg.vertical_limiter!r}")
    if cfg.vertical_positivity not in ("parabola_scaling", "none"):
        raise ValueError(f"vertical_positivity {cfg.vertical_positivity!r}")
    if not isinstance(cfg.positive_definite_limiter, bool):
        raise ValueError(f"positive_definite_limiter {cfg.positive_definite_limiter!r}: bool")
    validate_smoothing_width("upwind_width", cfg.upwind_width)
    validate_smoothing_width("limiter_width", cfg.limiter_width)
    if cfg.limiter_width > 1.0:
        # smooth_min_c1(r, 1, w) of a ratio r >= 0 stays >= 0 only for w <= 2
        # (above, the band reaches r = 0 and the multiplier goes negative,
        # reversing an empty donor's outflow; codex r4); a ratio width > 1 is
        # also no longer a smoothing of ICON's limiter
        raise ValueError(f"limiter_width {cfg.limiter_width!r}: at most 1 (a ratio band)")


def lsq_pseudoinverse(grid) -> jnp.ndarray:
    """icon4py ``compute_lsq_coeffs`` (icosahedron): ``(nCells, 2, 3)``
    weighted SVD pseudo-inverse of the gnomonic neighbour distances."""
    from legoesm.grids.icon_grid import gnomonic_projection

    lat = np.asarray(grid.cell_lat)
    lon = np.asarray(grid.cell_lon)
    c2e2c = np.asarray(grid.c2e2c)
    d = np.zeros((grid.n_cells, 3, 2))
    for j in range(3):
        d[:, j, 0], d[:, j, 1] = gnomonic_projection(lon, lat, lon[c2e2c[:, j]],
                                                     lat[c2e2c[:, j]], grid.radius)
    w = 1.0 / np.sqrt(np.sum(d ** 2, axis=2)) ** LSQ_WGT_EXP
    w = w / np.max(w, axis=1, keepdims=True)
    mat = w[:, :, None] * d                                  # (nC, 3, 2)
    u, s, vt = np.linalg.svd(mat, full_matrices=False)       # u (3,2), s (2), vt (2,2)
    pinv = np.einsum("nji,nj,nkj->nik", vt, 1.0 / s, u)      # V S^-1 U^T: (nC, 2, 3)
    return jnp.asarray(pinv * w[:, None, :])


@jax.custom_jvp
def _qdiv(a, s):
    """``a / s`` whose derivative is the STABLE quotient rule ``(da - (a/s)
    ds) / s``: JAX's ``-a ds / s**2`` overflows in float32 for column scales
    near 1e-20 (``s**2`` < tiny) and turns an admissible step's gradient NaN
    (codex 2026-12-13).  Same value; same derivative in exact arithmetic."""
    return a / s


@_qdiv.defjvp
def _qdiv_jvp(primals, tangents):
    a, s = primals
    ta, ts = tangents
    r = a / s
    return r, (ta - r * ts) / s


def _step(x, width, strict=False):
    """C1 Heaviside; width 0 = the reference ``x >= 0`` (``x > 0`` if strict)."""
    if width == 0:
        return ((x > 0) if strict else (x >= 0)).astype(x.dtype)
    return smoothstep_cubic(x / width + 0.5)


def _min_nonneg(a, b, width):
    """min(a, b) of NON-NEGATIVE arguments, band relative to ``a + b``.

    At positive width, C1 for ``a + b > 0`` but NOT differentiable at the
    origin, where the computational derivative is zero. Along the positive
    axes the value is zero, but along ``a = b = t > 0`` it is ``t * (1 - width/4)``.
    Roundoff near that origin can therefore change the propagated derivative
    on a constant tracer between compilations (issue 2982).

    Exactly 0 when both are 0 (the free-stream property), at most
    ``width/8 (a + b)`` below the min inside the band, exact outside;
    width 0 is ``jnp.minimum``. No near-origin surrogate derivative is used.
    """
    if width == 0:
        return jnp.minimum(a, b)
    s = a + b
    safe = jnp.where(s > 0, s, 1.0)
    return jnp.where(s > 0, smooth_min_c1(_qdiv(a, safe), _qdiv(b, safe), width) * s, 0.0)


def _col(x, f):
    return x.reshape((-1,) + (1,) * (f.ndim - 1)).astype(f.dtype)


# --------------------------------------------------------------------------- #
# horizontal: Miura 2nd order + positive-definite limiter
# --------------------------------------------------------------------------- #

def horizontal_tracer_flux(q, vn_traj, mass_flx_me, rhodz_now, dt, grid, pinv,
                           cfg: ICONTracerConfig):
    """Edge tracer mass flux ``(nE, nlev)`` [kg m-1 s-1 (x q)]."""
    vt = op.tangential_wind(vn_traj, grid)
    half = 0.5 * dt
    c2e2c = grid.c2e2c
    dq = q[c2e2c] - q[:, None]                                    # (nC, 3, nlev)
    gx = jnp.einsum("nj,njk->nk", pinv[:, 0], dq, precision="highest")
    gy = jnp.einsum("nj,njk->nk", pinv[:, 1], dq, precision="highest")
    vals = []
    for side in (0, 1):
        c = grid.e2c[:, side]
        d1 = -(vn_traj * half + _col(grid.pos_on_tplane_e_x[:, side], vn_traj))
        d2 = -(vt * half + _col(grid.pos_on_tplane_e_y[:, side], vn_traj))
        b1 = d1 * _col(grid.primal_normal_cell_x[:, side], vn_traj) + d2 * _col(
            grid.dual_normal_cell_x[:, side], vn_traj)
        b2 = d1 * _col(grid.primal_normal_cell_y[:, side], vn_traj) + d2 * _col(
            grid.dual_normal_cell_y[:, side], vn_traj)
        vals.append(q[c] + b1 * gx[c] + b2 * gy[c])
    s = _step(vn_traj, cfg.upwind_width)          # 1: upwind cell is e2c[0]
    flux = (s * vals[0] + (1.0 - s) * vals[1]) * mass_flx_me
    if cfg.horizontal_limiter == "positive_definite":
        # icon4py compute/apply_positive_definite_horizontal_multiplicative_flux_factor:
        # outflow = positive part of the SIGNED tracer flux leaving the cell; the
        # factor of the donor identified by the tracer flux's sign.  max(0, .)
        # and the sign selection are kept exact (continuous; the flux is zero
        # where the selection switches); min(1, ratio) is the RULE 5 switch.
        p_m = jnp.sum(jnp.maximum(0.0, flux[grid.c2e] * grid.geofac_div[:, :, None] * dt),
                      axis=1)
        ratio = q * rhodz_now / (p_m + _WP_EPS)
        r_m = smooth_min_c1(ratio, 1.0, cfg.limiter_width)
        e2c = grid.e2c
        flux = jnp.where(flux >= 0.0, flux * r_m[e2c[:, 0]], flux * r_m[e2c[:, 1]])
    return flux


# --------------------------------------------------------------------------- #
# vertical: PPM (ppm4gpu) + semi-monotonic limiter
# --------------------------------------------------------------------------- #

def _shift_down(x, j, fill=0.0):
    """y[:, k] = x[:, k + j] (zero-filled past the bottom)."""
    if j == 0:
        return x
    pad = jnp.full(x.shape[:1] + (j,) + x.shape[2:], fill, x.dtype)
    return jnp.concatenate([x[:, j:], pad], axis=1)


def _shift_up(x, j, fill=0.0):
    """y[:, k] = x[:, k - j] (zero-filled above the top)."""
    if j == 0:
        return x
    pad = jnp.full(x.shape[:1] + (j,) + x.shape[2:], fill, x.dtype)
    return jnp.concatenate([pad, x[:, :-j]], axis=1)


def _positive_parabola(q, f_up, f_low, qscale, width):
    """Zhang & Shu (2010) positivity-preserving scaling of a cell's PPM
    parabola: ``theta`` in [0, 1] with ``q + theta (p - q) >= 0`` on the whole
    cell for ``q >= 0``, applied to the parabola's deviation from its mean (so
    the cell mean is unchanged: conservative, not a fixer).

    ``p(x) = f_low + x (D + a6 (1 - x))`` on ``x`` in [0, 1] (``D = f_up -
    f_low``, ``a6 = 6 (q - (f_up + f_low)/2)``); its exact minimum over the
    cell is the smallest of the two faces and the value at the clipped
    vertex (the clip is exact: the minimum over a closed interval is a
    continuous function of the coefficients).  ``theta = min(1, q / (q -
    p_min))``; the RULE 5 forms (``smooth_min_c1``, width ``width``,
    relative) never exceed the hard ``min``, so positivity holds at every
    width; width 0 is the hard switch.  ``theta = 1`` (identity) wherever the
    parabola is already non-negative, outside the band."""
    D = f_up - f_low
    a6 = 6.0 * (q - 0.5 * (f_up + f_low))
    safe = jnp.where(a6 != 0.0, a6, 1.0)
    xs = jnp.where(a6 != 0.0, jnp.clip(_qdiv(D + a6, 2.0 * safe), 0.0, 1.0), 0.0)
    p_vert = f_low + xs * (D + a6 * (1.0 - xs))
    sm = lambda a, b: smooth_min_c1(_qdiv(a, qscale), _qdiv(b, qscale), width) * qscale  # noqa: E731
    # CONTINUOUS bound (codex r5): the smooth min of the two faces, lowered by
    # how far a CONVEX parabola's vertex dips below the lower face.  g >= 0,
    # and g = 0 exactly when the clipped vertex sits on a face (convex with
    # the vertex outside the cell) or the parabola is concave (its stationary
    # point is a maximum), so nothing switches at a6 = 0 (the former smooth
    # min over {faces, clipped vertex} counted a different face twice on the
    # two sides of zero curvature and jumped).  p_min <= the exact minimum
    # (smooth min <= hard min), so positivity holds at every width; width 0
    # is the exact minimum.
    g = jnp.where(a6 < 0.0, jnp.maximum(jnp.minimum(f_up, f_low) - p_vert, 0.0), 0.0)
    p_min = sm(f_up, f_low) - g
    den = q - p_min
    pos = den > 0.0
    ratio = jnp.where(pos, _qdiv(jnp.maximum(q, 0.0), jnp.where(pos, den, 1.0)), 2.0)
    return smooth_min_c1(ratio, 1.0, width)


def vertical_tracer_flux(q, mass_flx_ic, rhodz_now, dt, dz, cfg: ICONTracerConfig):
    """Upward tracer mass flux at half levels ``(nC, nlev+1)`` (icon4py
    ``PiecewiseParabolicMethod._compute_numerical_flux``)."""
    nC, nlev = q.shape
    _PPM_MAX_SWEEP = _max_sweep(nlev)
    w = cfg.limiter_width
    # mixing-ratio switches are smoothed relative to the column's magnitude
    # (widths in q units would depend on the tracer's units)
    # differentiated (codex 2026-12-13: a stop_gradient here gave the wrong
    # adjoint inside the smoothing band; the flux is homogeneous of degree 1
    # in q, so its derivative along q must be the flux itself)
    qscale = jnp.max(jnp.abs(q), axis=1, keepdims=True)
    qscale = jnp.where(qscale > 0, qscale, 1.0)      # all-zero column: any positive scale
    # ---- slope (k = 1..nlev-1; bottom uses the one-sided form)
    hm1, hp1 = _shift_up(dz, 1, 1.0), _shift_down(dz, 1, 1.0)
    qm1, qp1 = _shift_up(q, 1), _shift_down(q, 1)
    zfac_m1 = (q - qm1) / (dz + hm1)
    zfac = (qp1 - q) / (hp1 + dz)
    slope_a = dz / (hm1 + dz + hp1) * ((2 * hm1 + dz) * zfac + (dz + 2 * hp1) * zfac_m1)
    slope_b = dz / (hm1 + dz + dz) * (dz + 2 * dz) * zfac_m1
    k = jnp.arange(nlev)
    slope = jnp.where(k == nlev - 1, slope_b, slope_a)
    slope = jnp.where(k == 0, 0.0, slope)
    if cfg.vertical_limiter == "semi_monotonic":
        cmin_last = jnp.minimum(qm1, q)
        cmin = jnp.where(k == nlev - 1, cmin_last, jnp.minimum(cmin_last, qp1))
        sl = _min_nonneg(jnp.abs(slope), 2.0 * (q - cmin), w)
        sl = jnp.where(k == 0, slope, jnp.where(slope >= 0.0, sl, -sl))
        slope = sl
    # ---- face values at half levels (0..nlev)
    face = jnp.zeros((nC, nlev + 1), q.dtype)
    face = face.at[:, 0].set(q[:, 0]).at[:, nlev].set(q[:, nlev - 1])

    def quad(kh):    # face kh between cells kh-1 (m1) and kh
        h, h_m1 = dz[:, kh], dz[:, kh - 1]
        c, c_m1 = q[:, kh], q[:, kh - 1]
        return c * (1.0 - h / h_m1) + h / (h_m1 + h) * (h / h_m1 * c + c_m1)
    face = face.at[:, 1].set(quad(1)).at[:, nlev - 1].set(quad(nlev - 1))
    kh = np.arange(2, nlev - 1)
    if kh.size:
        hm2, hm1_, h, hp1_ = dz[:, kh - 2], dz[:, kh - 1], dz[:, kh], dz[:, kh + 1]
        cm1, c = q[:, kh - 1], q[:, kh]
        s_above, s_below = slope[:, kh - 1], slope[:, kh]
        g1 = hm1_ / (hm1_ + h)
        g2 = 1.0 / (hm2 + hm1_ + h + hp1_)
        g3 = (hm2 + hm1_) / (2.0 * hm1_ + h)
        g4 = (hp1_ + h) / (2.0 * h + hm1_)
        f = cm1 + g1 * (c - cm1) + g2 * ((2.0 * h * g1) * (g3 - g4) * (c - cm1)
                                         - g3 * hm1_ * s_below + g4 * h * s_above)
        face = face.at[:, kh].set(f)
    f_up, f_low = face[:, :-1], face[:, 1:]
    if cfg.vertical_limiter == "semi_monotonic":
        delta = f_up - f_low
        a6 = 6.0 * (q - 0.5 * (f_up + f_low))
        # icon4py: l_limit = |delta| < -a6; q < min(faces); f_up > f_low
        lim = _step(_qdiv(-a6 - jnp.abs(delta), qscale), w, True)
        under = _step(_qdiv(jnp.minimum(f_up, f_low) - q, qscale), w, True)
        upper = _step(_qdiv(f_up - f_low, qscale), w, True)
        lu_a, ll_a = q, q
        lu_b, ll_b = 3.0 * q - 2.0 * f_low, f_low
        lu_c, ll_c = f_up, 3.0 * q - 2.0 * f_up
        lu = under * lu_a + (1 - under) * (upper * lu_b + (1 - upper) * lu_c)
        ll = under * ll_a + (1 - under) * (upper * ll_b + (1 - upper) * ll_c)
        f_up = lim * lu + (1 - lim) * f_up
        f_low = lim * ll + (1 - lim) * f_low
    dq = 0.5 * (f_up - f_low)
    a1 = q - 0.5 * (f_up + f_low)
    if cfg.vertical_positivity == "parabola_scaling":
        # the parabola's deviation from the mean scaled by theta (both its
        # odd and even parts): every swept fraction draws a non-negative
        # amount, nested in the swept length, so q stays >= 0 at any Courant
        theta = _positive_parabola(q, f_up, f_low, qscale, w)
        dq, a1 = theta * dq, theta * a1

    # ---- Courant number at half levels (icon4py _compute_ppm4gpu_courant_number)
    z_mass = dt * mass_flx_ic                                   # (nC, nlev+1)
    kk = jnp.arange(nlev + 1)
    # cells below half level kh: index kh + j ; above: kh - 1 - j
    m_below = [jnp.concatenate([_shift_down(rhodz_now, j), jnp.zeros((nC, 1), q.dtype)], 1)
               for j in range(_PPM_MAX_SWEEP + 1)]
    m_above = [jnp.concatenate([jnp.zeros((nC, 1), q.dtype), _shift_up(rhodz_now, j)], 1)
               for j in range(_PPM_MAX_SWEEP + 1)]
    # zero mass flux is assigned to the upward branch (value-neutral: its flux
    # is 0), so the derivative at rest is the donor's mixing ratio
    pos = z_mass >= 0.0
    zm = z_mass
    cfl = jnp.zeros_like(z_mass)
    flag = jnp.ones_like(pos)
    jks_mass_b = m_below[0]
    for j in range(_PPM_MAX_SWEEP):
        inb = kk <= nlev - 1 - j
        hit = flag & pos & inb & (zm >= m_below[j])
        zm = zm - jnp.where(hit, m_below[j], 0.0)
        cfl = cfl + hit.astype(q.dtype)
        jks_mass_b = jnp.where(hit, m_below[j + 1], jks_mass_b)
        flag = hit
    # guarded denominators (the wall faces have zero-padded donors): no 0/0,
    # so reverse mode stays finite at the lid and the surface
    frac_b = jnp.where(pos, _qdiv(zm, jnp.where(pos & (jks_mass_b > 0), jks_mass_b, 1.0)), 0.0)
    # the swept-cell COUNT and the fractional remainder are carried apart
    # (codex r6): packed into one float (icon4py's z_cfl) the fraction is lost
    # to rounding near integer Courant numbers in float32 and the integer part
    # can round up (a constant tracer then doubled); identical in exact
    # arithmetic, and bitwise icon4py's for |Courant| < 1
    cnt_b, frc_b = cfl, jnp.where(frac_b < 1.0, frac_b, 1.0 - _WP_EPS)
    neg = ~pos
    zm = z_mass
    cfl = jnp.zeros_like(z_mass)
    flag = jnp.ones_like(neg)
    jks_mass_a = m_above[0]
    for j in range(_PPM_MAX_SWEEP):
        inb = kk >= 2 + j               # slevp1_ti + 1 + j with slevp1_ti = 1
        hit = flag & neg & inb & (jnp.abs(zm) >= m_above[j])
        zm = zm + jnp.where(hit, m_above[j], 0.0)
        cfl = cfl - hit.astype(q.dtype)
        jks_mass_a = jnp.where(hit, m_above[j + 1], jks_mass_a)
        flag = hit
    frac_a = jnp.where(neg, _qdiv(zm, jnp.where(neg & (jks_mass_a > 0), jks_mass_a, 1.0)), 0.0)
    cnt_a, frc_a = cfl, jnp.where(jnp.abs(frac_a) < 1.0, frac_a, _WP_EPS - 1.0)
    inner = (kk >= 1) & (kk <= nlev - 1)

    # ---- fractional flux (icon4py _compute_ppm4gpu_fractional_flux)
    wsign = jnp.where(pos, 1.0, -1.0)
    # |z_cfl| = js + cfrac: the count (exact integer) and the fraction (with a
    # nonzero slope at 0) taken apart, never through floor(js + cfrac)
    js = jnp.where(inner, jnp.where(pos, cnt_b, -cnt_a), 0.0)
    cfrac = jnp.where(inner, jnp.where(pos, frc_b, -frc_a), 0.0)
    # icon4py masks cfrac == 0; its contribution is then exactly 0 in value, so
    # the donor is kept active there (a nonzero derivative at zero / integer
    # Courant numbers, e.g. for AD from a state at rest)
    m1 = pos
    m2 = ~pos

    def gather(f, mb, ma, jsel):
        fb = [jnp.concatenate([_shift_down(f, j), jnp.zeros((nC, 1), f.dtype)], 1)
              for j in range(_PPM_MAX_SWEEP + 1)]
        fa = [jnp.concatenate([jnp.zeros((nC, 1), f.dtype), _shift_up(f, j)], 1)
              for j in range(_PPM_MAX_SWEEP + 1)]
        out = jnp.zeros((nC, nlev + 1), f.dtype)
        for j in range(_PPM_MAX_SWEEP + 1):
            out = out + jnp.where(mb & jsel(j), fb[j], 0.0) + jnp.where(ma & jsel(j), fa[j], 0.0)
        return out

    eq = lambda j: js == j        # noqa: E731
    cc_j = gather(q, m1, m2, eq)
    dq_j = gather(dq, m1, m2, eq)
    a1_j = gather(a1, m1, m2, eq)
    q_int = cc_j + wsign * (dq_j * (1.0 - cfrac)) - a1_j * (1.0 - 3.0 * cfrac
                                                             + 2.0 * cfrac * cfrac)
    # donor index bound: upward donors kk + js are bounded by the Courant
    # count; downward donors kk - 1 - js must be >= 0.  (icon4py tests
    # ``kk - js >= slev`` for both directions, which drops valid upward donors
    # below the second half level -- a deviation recorded in docs/icon_nh.md.)
    in_slev = jnp.where(pos, True, kk.astype(q.dtype) - 1.0 - js >= 0.0)
    # ---- integer flux (icon4py _compute_ppm4gpu_integer_flux)
    jsi = js - 1.0
    in_slev_i = jnp.where(pos, True, kk.astype(q.dtype) - 1.0 - jsi >= 0.0)
    # ANCHORED to the air flux through the FRACTIONAL donor (codex r8/r9):
    # ``q_int F + sum_j (q_j - q_int) m_j / dt`` over the fully swept donors
    # -- icon4py's ``(sum_j q_j m_j + swept q_int) / dt`` in exact arithmetic
    # (``|F dt| = sum_j m_j + swept``), with no swept remainder and no
    # ``dt F / dt`` round trip: a uniform tracer moves exactly with the air
    # flux the air-mass update uses, and a fully swept donor's content
    # enters as its own ``q_j m_j`` (float32 counterexamples: uniform q = 1
    # -> -1 from separately rounded sums; q = [0, 1, 0] -> -1/3 from a
    # rounded remainder; q = 1 -> 0 from the dt round trip).  Slope at rest:
    # ``q_int``.
    qb = [jnp.concatenate([_shift_down(q, j), jnp.zeros((nC, 1), q.dtype)], 1)
          for j in range(_PPM_MAX_SWEEP + 1)]
    qa = [jnp.concatenate([jnp.zeros((nC, 1), q.dtype), _shift_up(q, j)], 1)
          for j in range(_PPM_MAX_SWEEP + 1)]
    dev = jnp.zeros((nC, nlev + 1), q.dtype)
    for j in range(_PPM_MAX_SWEEP + 1):
        sel = jsi >= j
        dev = dev + jnp.where(m1 & sel, (qb[j] - q_int) * m_below[j], 0.0) \
            + jnp.where(m2 & sel, (qa[j] - q_int) * m_above[j], 0.0)
    upflux = (jnp.where(in_slev, q_int * mass_flx_ic, 0.0)
              + jnp.where(in_slev_i, wsign * dev / dt, 0.0))
    # no-flux lid and surface
    return jnp.where(inner, upflux, 0.0)


# --------------------------------------------------------------------------- #
# 3-D step (Godunov / Marchuk splitting)
# --------------------------------------------------------------------------- #

def intermediate_airmass(mass_flx_ic, airmass_now, airmass_new, dt):
    """icon4py ``apply_density_increment``: the Marchuk intermediate air mass,
    ``(vertical-first, horizontal-first)`` = ``(m_now + dt dF_v,
    max(0.1 m_new, m_new) - dt dF_v)``."""
    vinc = dt * (mass_flx_ic[:, 1:] - mass_flx_ic[:, :-1])    # bottom minus top
    return airmass_now + vinc, jnp.maximum(0.1 * airmass_new, airmass_new) - vinc


def vertical_step(q, mass_flx_ic, m_now, m_new, dt, dz, cfg: ICONTracerConfig):
    """Vertical PPM half step: ``(q m_now + dt dF_tracer) / m_new``."""
    fl = vertical_tracer_flux(q, mass_flx_ic, m_now, dt, dz, cfg)
    if cfg.positive_definite_limiter:
        # ICON's exact min(1, .) (no RULE 5 band; user decision, codex r13)
        fl = pd.limit_column_fluxes(q * m_now, fl, dt)
    return _qdiv(q * m_now + dt * (fl[:, 1:] - fl[:, :-1]), m_new)


def advect_tracer(q, vn_traj, mass_flx_me, mass_flx_ic, airmass_now, airmass_new, dt,
                  even, grid, dz, pinv, cfg: ICONTracerConfig):
    """One tracer step (icon4py ``GodunovSplittingAdvection._advect``).
    ``even`` (traced 0/1): vertical first when 1, horizontal first when 0.
    The intermediate air mass must be positive (checked by
    :func:`advect_tracers`)."""
    m_vfirst, m_hfirst = intermediate_airmass(mass_flx_ic, airmass_now, airmass_new, dt)
    div_h = lambda f: op.divergence(f, grid)                  # noqa: E731

    def h_step(qq, m_now, m_new):
        fl = horizontal_tracer_flux(qq, vn_traj, mass_flx_me, m_now, dt, grid, pinv, cfg)
        return _qdiv(qq * m_now - dt * div_h(fl), m_new)

    def v_step(qq, m_now, m_new):
        return vertical_step(qq, mass_flx_ic, m_now, m_new, dt, dz, cfg)

    def vert_first(_):
        return h_step(v_step(q, airmass_now, m_vfirst), m_vfirst, airmass_new)

    def horiz_first(_):
        return v_step(h_step(q, airmass_now, m_hfirst), m_hfirst, airmass_new)

    return jax.lax.cond(even > 0.5, vert_first, horiz_first, None)


def advect_tracers(tracers, prep, airmass_now, airmass_new, dt, even, grid, metrics, pinv,
                   cfg: ICONTracerConfig):
    """All tracers ``(nC, nlev, ntr)`` (vmapped over the tracer axis).

    STRICT PATH (vote 2026-12-02, codex A / author A; horizontal part codex
    review r1): positive air masses
    before and after the step do not make the Marchuk intermediate mass of
    the selected order positive (a vertical mass-flux Courant number >= 1
    against the horizontal increment).  icon4py has no guard; here a
    non-positive intermediate mass of the order actually taken fails the
    step (``equinox.error_if`` + a NaN poison on the tracers, the repo's
    Kessler / Morrison strict pattern: ``error_if`` sits outside AD, so the
    poison keeps ``jit(grad(.))`` from returning a finite gradient of an
    invalid step) instead of dividing by it."""
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("ICON tracer transport runs in float64 (ICON wp = double, "
                         "TRANSPORT_DTYPE): enable JAX x64")
    store = tracers.dtype
    w_prep = jax.tree.map(_wp, prep)
    w_now, w_new, w_dt = _wp(airmass_now), _wp(airmass_new), _wp(dt)
    out = jax.vmap(lambda qq: advect_tracer(  # noqa: E731
        qq, w_prep.vn_traj, w_prep.mass_flx_me, w_prep.mass_flx_ic, w_now, w_new,
        w_dt, even, grid, _wp(metrics.ddqz_z_full), pinv, cfg), in_axes=2,
        out_axes=2)(_wp(tracers))
    return guard_inadmissible(
        out.astype(store),
        inadmissible_transport_step(prep, airmass_now, airmass_new, dt, even, grid, cfg),
        inputs=(tracers, prep, airmass_now, airmass_new, even, dt))


def inadmissible_transport_step(prep, airmass_now, airmass_new, dt, even, grid,
                                cfg: ICONTracerConfig):
    """Traced bool: the tracer step of these fluxes is inadmissible (see
    :func:`advect_tracers`), judged at the transport's working precision."""
    prep, airmass_now, airmass_new, dt = (
        jax.tree.map(_wp, x) for x in (prep, airmass_now, airmass_new, dt))
    m_v, m_h = intermediate_airmass(prep.mass_flx_ic, airmass_now, airmass_new, dt)
    vfirst = even > 0.5
    # every air mass a sweep divides by: the selected intermediate one and the
    # endpoints (codex r2: positive intermediates with a zero final mass)
    # ``~(x > 0)`` also rejects NaN; a non-positive or non-finite step length
    # divides PPM's Courant numbers by zero (codex r4)
    m_sel = jnp.where(vfirst, m_v, m_h)
    bad_mid = (jnp.any(~(m_sel > 0.0)) | ~jnp.all(jnp.isfinite(m_sel)) | jnp.any(~(airmass_new > 0.0))
               | jnp.any(~(airmass_now > 0.0)) | ~(jnp.asarray(dt) > 0.0)
               | ~jnp.isfinite(jnp.asarray(dt)) | ~jnp.all(jnp.isfinite(airmass_new))
               | ~jnp.all(jnp.isfinite(airmass_now)))
    # drained layers (see DRAINED_LAYER_RTOL): start-of-step (a divisor of the
    # PPM Courant fractions; vote r13 A/A/A), selected intermediate and final
    # (the intermediate of the order not taken divides nothing)
    floor = DRAINED_LAYER_RTOL * jnp.mean(airmass_now, axis=1, keepdims=True)
    bad_mid = (bad_mid | jnp.any(airmass_now < floor) | jnp.any(m_sel < floor)
               | jnp.any(airmass_new < floor))
    # non-finite transport fluxes (codex r11: a NaN horizontal mass flux made
    # the outflow test below false, so the guard stayed off)
    bad_mid = bad_mid | ~jnp.all(jnp.array(
        [jnp.all(jnp.isfinite(x)) for x in (prep.vn_traj, prep.mass_flx_me, prep.mass_flx_ic)]))
    # horizontal admissibility (codex merge review r1): Miura is a one-cell
    # scheme, so the AIR leaving a cell through its edges in the step must be
    # less than the air mass the horizontal sweep starts from (m_now when
    # horizontal-first, the vertical-first intermediate mass otherwise);
    # beyond it the positive-definite limiter caps the tracer outflow below
    # the air outflow and a constant mixing ratio is no longer kept
    # ... with the limiter's smooth band (codex r2): the free stream needs
    # m / out >= 1 + limiter_width / 2, where smooth_min_c1(ratio, 1) is
    # exactly 1 (at width 0: m > out)
    out_h = dt * jnp.sum(jnp.maximum(
        0.0, prep.mass_flx_me[grid.c2e] * grid.geofac_div[:, :, None]), axis=1)
    m_h_in = jnp.where(vfirst, m_v, airmass_now)
    if cfg.horizontal_limiter == "positive_definite":
        bad_h = jnp.any(out_h * (1.0 + 0.5 * cfg.limiter_width) >= m_h_in)
    else:
        bad_h = jnp.any(out_h >= m_h_in)
    return bad_mid | bad_h


def guard_inadmissible(tree, bad, inputs=()):
    """Fail (``equinox.error_if``) and NaN-poison EVERY floating leaf of
    ``tree`` when ``bad``: whatever part of the step a caller keeps depends on
    the check, so jit cannot drop it (codex review 2026-12-13: a guard on the
    tracers alone is dead code for a caller that keeps only the dynamics).
    The poison's DERIVATIVE also carries ``where(bad, nan, 0)`` times the
    tangent of every floating leaf of ``inputs`` (the step's inputs), so a
    ``jit(grad(.))`` of any kept output with respect to any input is NaN on
    a rejected step, even where the output does not depend on that input
    (codex r2).  Admissible step: values bitwise, derivatives exact."""
    import equinox as eqx
    tree = eqx.error_if(
        tree, bad,
        "ICON tracer transport: inadmissible step -- the Marchuk intermediate "
        "air mass of the selected splitting order is non-positive (vertical "
        "mass-flux Courant number >= 1 against the horizontal mass increment), "
        "or a final air mass is non-positive, or a cell's horizontal air "
        "outflow reaches the air mass the horizontal sweep starts from (less "
        "the limiter's smoothing band: horizontal Courant number >= 1), or a "
        "layer's start-of-step, selected intermediate or final air mass is "
        "below DRAINED_LAYER_RTOL of its column's mean layer mass (drained "
        "layer), or dt, an air mass, a trajectory wind or a mass flux is "
        "non-finite; shorten the step")
    floating = lambda x: (x is not None and  # noqa: E731
                          jnp.issubdtype(jnp.result_type(x), jnp.floating))
    anchor = [jnp.asarray(x) for x in jax.tree.leaves(inputs) if floating(x)]
    return jax.tree.map(lambda x: _poison(x, bad, anchor) if floating(x) else x, tree)


@jax.custom_jvp
def _poison(x, bad, anchor):
    return x * jnp.where(bad, jnp.nan, 1.0).astype(jnp.result_type(x))


@_poison.defjvp
def _poison_jvp(primals, tangents):
    x, bad, anchor = primals
    tx, _, ta = tangents
    dt_ = jnp.result_type(x)
    nan0 = jnp.where(bad, jnp.nan, 0.0).astype(dt_)
    # masked BEFORE the reduction: an admissible step sums exact zeros (no
    # overflow of large finite tangents into inf * 0 = NaN; codex r3)
    t = sum((jnp.sum(jnp.where(bad, b, 0.0)).astype(dt_) for b in ta), jnp.zeros((), dt_))
    return _poison(x, bad, anchor), tx * jnp.where(bad, jnp.nan, 1.0).astype(dt_) + nan0 * t
