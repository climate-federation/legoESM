"""Direct test of ``scripts/validate/ocean_bench/predictability_spread.py`` helpers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.validate.ocean_bench import predictability_spread as P  # noqa: E402


def test_tau_half_plateau_on_a_saturating_curve():
    t = np.arange(1, 301)
    curve = 1.0 - np.exp(-t / 50.0)              # half of the plateau (~1) at t = 50 ln 2 = 34.7
    tau, plat = P.tau_half_plateau(curve, 60)
    assert tau == 35 and abs(plat - 1.0) < 1e-2
    assert P.tau_half_plateau(np.r_[np.zeros(10), np.ones(5)], 1)[0] == 11


def test_spread_curve_is_area_weighted_member_variance():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((5, 3, 4, 6))
    w = np.zeros((4, 6)); w[1, 2] = 2.0; w[3, 0] = 1.0
    got = P.spread_curve(m, w)
    v = np.var(m, axis=0, ddof=1)
    np.testing.assert_allclose(got, (2 * v[:, 1, 2] + v[:, 3, 0]) / 3, rtol=1e-12)


def test_region_masks_and_face_centring():
    lat, lon = np.arange(-89.5, 90.0), np.arange(360.0)
    wbc = P.region_mask(lat, lon, "western boundary currents")
    mid = P.region_mask(lat, lon, "midlatitudes")
    assert wbc[lat.tolist().index(35.5), 290] and not mid[lat.tolist().index(35.5), 290]
    assert mid[lat.tolist().index(35.5), 200] and not (wbc & mid).any()
    u = np.arange(361.0)[None].repeat(180, 0)
    assert P.centred("u0", u).shape == (180, 360) and P.centred("u0", u)[0, 0] == 0.5
    assert P.centred("v0", np.zeros((181, 360))).shape == (180, 360)


def test_grad_rows_parse_the_trainer_log(tmp_path):
    f = tmp_path / "log.out"
    f.write_text("[bulk] sample 0 (2001-01-01) days 10 loss 0.2 raw-space grad {'A_h': -0.5, 'K_v': 2.0}\n"
                 "[bulk] sample 1 (2002-01-01) days 10 loss 0.3 raw-space grad {'A_h': 3.0, 'K_v': 1.0}\n")
    assert P.grad_rows([f]) == [(10, 3.0)]


def test_oras5_currents_filtered_as_the_model_faces_to_centres():
    """Model u: ORAS5 centres -> faces (mean of neighbours) -> centres; the ORAS5-side filter
    must give the same field."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((180, 360))
    faces = np.concatenate([0.5 * (x[:, -1:] + x[:, :1]), 0.5 * (x[:, :-1] + x[:, 1:]),
                            0.5 * (x[:, -1:] + x[:, :1])], axis=1)
    np.testing.assert_allclose(P.centred("u0", faces), P.oras5_like_model("u0", x), rtol=1e-12, atol=1e-14)
    vf = np.concatenate([x[:1], 0.5 * (x[:-1] + x[1:]), x[-1:]], axis=0)
    np.testing.assert_allclose(P.centred("v0", vf)[1:-1], P.oras5_like_model("v0", x)[1:-1], rtol=1e-12, atol=1e-14)


def test_grad_rows_survive_non_finite_gradients(tmp_path):
    f = tmp_path / "log.out"
    f.write_text("[bulk] sample 0 (2001-01-01) days 30 loss nan raw-space grad {'A_h': nan, 'K_v': -inf}\n")
    d, g = P.grad_rows([f])[0]
    assert d == 30 and not np.isfinite(g)
