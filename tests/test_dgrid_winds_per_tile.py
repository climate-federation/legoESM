"""Smoke tests for ``plot_dgrid_winds_per_tile`` (issue #274)."""

from __future__ import annotations

import os
import tempfile

import jax.numpy as jnp
import pytest


def test_plot_dgrid_winds_per_tile_writes_png():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from legoesm.visualization.maps import plot_dgrid_winds_per_tile

    n = 8
    rng = jnp.linspace(-10.0, 10.0, 6 * (n + 1) * (n + 1)).reshape(
        6, n + 1, n + 1
    )
    u_d = rng
    v_d = jnp.roll(rng, 1, axis=0)

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "dgrid.png")
        fig, axes = plot_dgrid_winds_per_tile(
            u_d, v_d, title="test", save_path=out,
        )
        assert axes.shape == (6, 2)
        assert os.path.isfile(out) and os.path.getsize(out) > 0
        matplotlib.pyplot.close(fig)


def test_plot_dgrid_winds_per_tile_rejects_shape_mismatch():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from legoesm.visualization.maps import plot_dgrid_winds_per_tile

    u_d = jnp.zeros((6, 5, 5))
    v_d = jnp.zeros((6, 5, 6))
    with pytest.raises(ValueError, match="shape mismatch"):
        plot_dgrid_winds_per_tile(u_d, v_d)


def test_plot_dgrid_winds_per_tile_rejects_non_cubed_sphere():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from legoesm.visualization.maps import plot_dgrid_winds_per_tile

    u_d = jnp.zeros((4, 5, 5))
    v_d = jnp.zeros((4, 5, 5))
    with pytest.raises(ValueError, match="leading axis size 6"):
        plot_dgrid_winds_per_tile(u_d, v_d)


def test_plot_dgrid_winds_per_tile_accepts_fv3_edge_stagger():
    """FV3 native D-grid: u_d on south/north edges (6, n, n+1),
    v_d on west/east edges (6, n+1, n) — also a valid input."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from legoesm.visualization.maps import plot_dgrid_winds_per_tile

    n = 8
    u_d = jnp.ones((6, n, n + 1))
    v_d = jnp.ones((6, n + 1, n))

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "dgrid_fv3.png")
        fig, axes = plot_dgrid_winds_per_tile(u_d, v_d, save_path=out)
        assert axes.shape == (6, 2)
        assert os.path.isfile(out)
        matplotlib.pyplot.close(fig)
