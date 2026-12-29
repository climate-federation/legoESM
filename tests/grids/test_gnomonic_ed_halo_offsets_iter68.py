"""iter68: gnomonic_ed halo interpolation offsets (`compute_halo_interp_offsets_ed`).

The cross-face fractional-index correction for the FV3 gnomonic_ed grid, the
gating blocker codex flagged (must NOT reuse the equiangular offsets).  Computed
by position-matching each face's first-halo cell to its neighbour's in-domain
edge strip on the actual extended gnomonic_ed centres.

These tests pin the contract + that the offsets are genuinely gnomonic_ed-
specific (differ from equiangular), bounded, and improve halo continuity vs no
correction.  NOTE: the offset is a SUB-CELL refinement; cross-face linear-interp
error dominates field tests, so equiangular-vs-gnomonic_ed sub-cell optimality
is below the field-test noise floor — final validation is the gated dynamical
run (W5 C96 eigenmode).
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.grids.halo import (  # noqa: E402
    compute_halo_interp_offsets, compute_halo_interp_offsets_ed,
    compute_halo_interp_offsets_ed_h2, compute_halo_interp_offsets_ed_h3,
    compute_halo_interp_offsets_h3, pad_halo, pad_halo_4d,
)
from legoesm.grids.cubed_sphere import (  # noqa: E402
    _compute_gnomonic_ed_lonlat, create_cubed_sphere, gnomonic_ed_padded_centers,
    lonlat_to_cartesian, rotate_winds_geo_to_grid, unit_vect_latlon,
)
from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid  # noqa: E402
from legoesm.core.operators_cdgrid import (  # noqa: E402
    center_to_dgrid_vector, cgrid_divergence, cgrid_tracer_advection_fct,
    dgrid_to_cgrid,
)


def test_contract_and_bounded():
    n = 24
    off = np.asarray(compute_halo_interp_offsets_ed(n))
    assert off.shape == (6, 4, n)
    assert np.all(np.isfinite(off))
    # corner mismatch is sub-cell: it tends to half a cell beside a cube corner,
    # as on the equiangular grid.
    assert np.abs(off).max() < 0.5, "offset exceeds half a cell — suspicious"


def _halo_rows(padded, halo):
    """The halo without its corner blocks, ``(halo, 6, 4, n, ...)``: rows from the
    face outwards, edges W, E, S, N as in the offsets."""
    h, p = halo, padded
    return np.stack([np.stack([
        p[:, h - 1 - d, h:-h], p[:, d - h, h:-h],
        p[:, h:-h, h - 1 - d], p[:, h:-h, d - h]], 1) for d in range(h)])


def _position_error(n, offsets):
    """Largest distance [cells] between where ``offsets`` ``(6, 4, halo, n)`` read
    a halo cell and the centre of that cell on the face's own grid, by row."""
    def xyz(lonlat):
        return jnp.stack(lonlat_to_cartesian(*lonlat), -1)
    halo = offsets.shape[2]
    got = pad_halo_4d(xyz(_compute_gnomonic_ed_lonlat(n)), halo=halo,
                      interp_offsets=offsets if halo > 1 else offsets[:, :, 0])
    want = xyz(gnomonic_ed_padded_centers(n, halo))[:, 1:-1, 1:-1]
    miss = np.linalg.norm(np.asarray(got - want), axis=-1)
    return (_halo_rows(miss, halo).max(axis=(1, 2, 3))
            / np.sqrt(4 * np.pi / (6 * n * n)))


def test_every_halo_row_is_read_at_its_own_place():
    """The halo cells lie where the face's own grid continues, better at every
    refinement.  Rows 2 and 3 used the offsets of row 1 and the cell beside a cube
    corner was a copy: both 0.4 to 0.5 cells off at any resolution (#3250)."""
    worst = np.stack([_position_error(n, compute_halo_interp_offsets_ed_h3(n))
                      for n in (12, 24, 48)])
    print("largest position error [cells], rows 1 to 3:", worst.tolist())
    assert np.all(worst[1:] < 0.6 * worst[:-1]), worst
    assert np.all(worst[-1] < 0.1), worst


def test_gnomonic_ed_specific():
    """The equiangular offsets are the wrong geometry on a gnomonic_ed grid
    (codex's gating concern): they read the halo in the wrong place."""
    n = 48
    ed = _position_error(n, compute_halo_interp_offsets_ed(n)[:, :, None])
    equiangular = _position_error(n, compute_halo_interp_offsets(n)[:, :, None])
    print("position error [cells]: ed", ed, "equiangular", equiangular)
    assert ed[0] < 0.5 * equiangular[0]


def test_only_the_cells_beside_a_cube_corner_take_the_two_point_rule():
    """An index outside the strip selects that rule.  Only the ends of row 1 on
    the ed grid have one: the equiangular halo is unchanged."""
    for n in (8, 24):
        for offsets, ends in ((compute_halo_interp_offsets_ed_h3(n), True),
                              (compute_halo_interp_offsets_h3(n), False)):
            index = np.arange(n) + np.asarray(offsets)
            want = np.zeros((6, 4, 3, n), bool)
            want[:, :, 0, [0, -1]] = ends
            assert np.array_equal((index < 0) | (index > n - 1), want)


@pytest.mark.parametrize("halo, build", [
    (1, compute_halo_interp_offsets_ed), (2, compute_halo_interp_offsets_ed_h2),
    (3, compute_halo_interp_offsets_ed_h3)])
def test_halo_beside_a_cube_corner_is_a_mean_of_two_cells(halo, build):
    """Thin ice and thin layers stay positive there: both weights are.  The copy
    had the first weight only, a 3-point rule a negative third one (#3250)."""
    n = 12
    rng = np.random.default_rng(3250)
    ice = jnp.asarray(np.where(rng.random((6, n, n)) < 0.7, 0.0,
                               rng.random((6, n, n))))
    offsets = build(n)
    w = np.abs(np.asarray(offsets).reshape(6, 4, halo, n)[:, :, 0, [0, -1]])
    assert 0.4 < w.min() and w.max() < 0.5
    copied = _halo_rows(np.asarray(pad_halo(ice, halo=halo)), halo)[0]
    want = (1 - w) * copied[..., [0, -1]] + w * copied[..., [1, -2]]
    for got in (pad_halo(ice, halo=halo, interp_offsets=offsets),
                pad_halo_4d(ice[..., None], halo=halo,
                            interp_offsets=offsets)[..., 0]):
        got = _halo_rows(np.asarray(got), halo)[0][..., [0, -1]]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
        assert got.min() >= 0.0


def test_tracer_tendency_converges_beside_cube_edges_and_corners():
    """Error of the cube ocean's horizontal tracer tendency against ``-V.grad q``
    (oblique rotation, smooth tracer): it did not shrink with resolution (#3250)."""
    errors = {"edge": [], "corner": []}
    for n in (24, 48, 96):
        grid = create_cubed_sphere(n, gnomonic="ed", dtype=jnp.float64)
        cd = create_cubed_sphere_cdgrid(grid, metric_dtype=jnp.float64)
        x, y, z = p = jnp.stack(lonlat_to_cartesian(grid.lon, grid.lat))
        wind = jnp.cross(jnp.array([1.0, 2.0, -3.0]), p, axisb=0)       # (6, n, n, 3)
        q = x + 0.5 * x * y - y * z
        exact = -jnp.sum(wind * jnp.stack(
            [1 + 0.5 * y, 0.5 * x - z, -y], -1), -1)
        u, v = rotate_winds_geo_to_grid(*(
            jnp.sum(wind * e, -1) for e in unit_vect_latlon(grid.lon, grid.lat)),
            grid.angle)
        uc, vc = dgrid_to_cgrid(*center_to_dgrid_vector(u, v, cd), cd)
        got = grid.radius * (cgrid_tracer_advection_fct(q, uc, vc, cd)
                             + q * cgrid_divergence(uc, vc, cd))
        error = np.asarray(got - exact)
        rim = np.zeros(n, int)
        rim[[0, -1]] = 1
        rim = np.broadcast_to(rim[:, None] + rim, (6, n, n))
        for name, sides in (("edge", 1), ("corner", 2)):
            errors[name].append(np.sqrt(np.mean(error[rim == sides]**2)
                                        / np.mean(np.asarray(exact)**2)))
    print("error / typical tendency at C24, C48, C96:", errors)
    for name, factor in (("edge", 0.4), ("corner", 0.7)):
        e = errors[name]
        assert e[1] < factor * e[0] and e[2] < factor * e[1], errors


def test_offsets_help_vs_none():
    """Using the gnomonic_ed offsets in pad_halo improves cross-seam continuity
    of a smooth field vs no correction (sign/scale sanity)."""
    n = 24
    off = jnp.asarray(compute_halo_interp_offsets_ed(n))
    lon, lat = (np.asarray(a) for a in _compute_gnomonic_ed_lonlat(n))
    fld = np.sin(lat) + 0.3 * np.cos(lat) * np.cos(lon)

    def seam(offsets):
        fp = np.asarray(pad_halo_4d(jnp.asarray(fld[..., None]), halo=1,
                                    interp_offsets=offsets))[..., 0]
        rs = []
        for f in range(6):
            a = fp[f]
            gi = np.sqrt(np.mean(np.concatenate([
                (a[2:-1, 1:-1] - a[1:-2, 1:-1]).ravel(),
                (a[1:-1, 2:-1] - a[1:-1, 1:-2]).ravel()]) ** 2))
            sm = np.concatenate([a[1, 1:-1] - a[0, 1:-1], a[-1, 1:-1] - a[-2, 1:-1],
                                 a[1:-1, 1] - a[1:-1, 0], a[1:-1, -1] - a[1:-1, -2]])
            rs.append(np.sqrt(np.mean(sm ** 2)) / (gi + 1e-30))
        return max(rs)

    assert seam(off) <= seam(None) + 1e-6, (
        "gnomonic_ed offsets worsen seam continuity vs no offset (sign error?)")
