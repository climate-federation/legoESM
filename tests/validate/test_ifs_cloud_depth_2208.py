"""Instrument controls for #2208; science execution is CPU SLURM only."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from scripts.plot.plot_ifs_ascent_vs_nlev import plot_cloud_depth
from scripts.validate.ifs_cloud_depth_2208 import depth_snapshot, run_case
from tests.atmosphere.test_bechtold_ifs_oracle import _DX, _deep_column, _kwargs


def test_depth_snapshot_half_level_indices_and_threshold():
    # Padding is a duplicate top, not an extra physical interface. Base=4 means
    # 90000 Pa, top=2 means 30000 Pa; wrong full-level/off-by-one maps fail.
    ph = jnp.array([1000.0, 1000.0, 30000.0, 50000.0, 90000.0, 101300.0])
    s = depth_snapshot(ph, 4, 2, 1, True, 60000.0)
    assert float(s["base_pa"]) == 90000.0
    assert float(s["top_pa"]) == 30000.0
    assert float(s["depth_pa"]) == 60000.0
    assert bool(s["depth_ge_threshold"])  # equality belongs to deep
    assert not bool(depth_snapshot(ph, 4, 2, 1, True, 60001.0)["depth_ge_threshold"])


def test_l32_full_wrapper_instrumentation_is_observational(tmp_path, request):
    """Full driver path, plus every returned array against the plain call."""
    previous = get_policy()
    request.addfinalizer(lambda: set_policy(previous))
    set_policy(PrecisionPolicy.fp64())
    row, observed = run_case(32)
    T, q, pf, ph = (a.astype(jnp.float64) for a in _deep_column(nlev=32))
    plain, _, _ = bechtold_convection(
        T, q, pf, ph, config=BechtoldConfig(use_ifs_ascent=True, dx_m=_DX),
        **_kwargs(*T.shape))
    max_difference = 0.0
    for a, b in zip(jax.tree.leaves(observed), jax.tree.leaves(plain), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0.0, equal_nan=False)
        max_difference = max(max_difference, float(np.max(np.abs(
            np.asarray(a).astype(float) - np.asarray(b).astype(float)))))
    print(f"Full-wrapper observational parity: max absolute difference {max_difference:.17g}")
    assert row["input_dtype"] == "float64"
    assert row["wrapper_ktype"] == row["stages"]["final"]["ktype"]
    for stage in ("trigger", "ascent_exit", "final"):
        s = row["stages"][stage]
        assert s["base_pa"] == pytest.approx(float(ph[0, s["kcbot"] - 1]), rel=1e-10)
        assert s["top_pa"] == pytest.approx(float(ph[0, s["kctop"] - 1]), rel=1e-10)
        assert s["depth_pa"] == pytest.approx(s["base_pa"] - s["top_pa"], rel=1e-10)
    # These are stage observations, not the broad PMFU extent.
    assert row["stages"]["ascent_entry"]["ktype"] == row["stages"]["trigger"]["ktype"]
    assert row["stages"]["final"]["ldcum"]
    assert (row["stages"]["trigger"]["kcbot"], row["stages"]["trigger"]["kctop"]) == (12, 5)
    assert (row["stages"]["final"]["kcbot"], row["stages"]["final"]["kctop"]) == (12, 6)
    assert row["stages"]["final"]["ktype"] == 2
    plot = tmp_path / "depth.png"
    plot_cloud_depth(dict(rows=[row], sha="test"), plot)
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cam_l32_post_ascent_depth_counterfactual(request):
    previous = get_policy()
    request.addfinalizer(lambda: set_policy(previous))
    set_policy(PrecisionPolicy.fp64())
    base, _ = run_case(32, cam=True)
    counter, _ = run_case(32, cam=True, threshold_pa=10000.0)
    assert base["inputs_sha256"] == counter["inputs_sha256"]
    assert base["config"] == counter["config"]
    assert base["stages"]["ascent_entry"] == counter["stages"]["ascent_entry"]
    for stage in ("trigger", "ascent_exit"):
        for field in ("base_pa", "top_pa", "depth_pa", "kcbot", "kctop", "ktype", "ldcum"):
            assert base["stages"][stage][field] == counter["stages"][stage][field]
    assert base["stages"]["trigger"]["depth_ge_threshold"]
    assert counter["stages"]["trigger"]["depth_ge_threshold"]
    assert not base["stages"]["ascent_exit"]["depth_ge_threshold"]
    assert counter["stages"]["ascent_exit"]["depth_ge_threshold"]
    assert (base["wrapper_ktype"], counter["wrapper_ktype"]) == (2, 1)
    print("CAM L32 controlled depth split: 20000 -> 10000 Pa; KTYPE 2 -> 1; upstream unchanged")


def test_legacy_driver_does_not_label_flux_extent_as_cloud_base(tmp_path, monkeypatch):
    """The retired interpretation must stop appearing in the original tool."""
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    from scripts.plot import plot_ifs_ascent_vs_nlev as legacy

    # Mock science outputs: this tests the actual legacy driver/export/labels,
    # not a second model experiment or any claimed scientific numbers.
    monkeypatch.setattr(legacy, "probe", lambda nlev, sign, cam=False: dict(
        nlev=nlev, sign=sign, cam_l32=cam, ktype=1, top_hPa=200.0,
        base_hPa=900.0, d_eps_deep=0.0))
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **k: figures.append(fig))
    legacy.main(tmp_path)
    fig, = figures
    labels = fig.axes[0].get_legend_handles_labels()[1]
    try:
        assert all("cloud base" not in label for label in labels)
        assert "mass-flux extent (fluxes upward)" in labels
        assert fig.axes[0].get_title().startswith("Mass-flux top")
    finally:
        plt.close(fig)
