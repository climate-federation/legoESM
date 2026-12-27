"""Direct test for the #2765 terrain-restart plotter: the "after" curve is
the driver's product against the state terrain, so it must sit under the
restart tolerance, while the untruncated bell ("before") must not."""

from scripts.plot.plot_spectral_terrain_restart_2765 import terrain_gaps


def test_terrain_gaps_before_above_after_below_tolerance(tmp_path):
    lat, before, after, tol = terrain_gaps(tmp_path)
    assert lat.shape == before.shape == after.shape
    assert before.max() > tol
    assert after.max() <= tol
