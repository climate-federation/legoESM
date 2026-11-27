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


def _land_grid():
    """6x8 grid, one land cell, faces open only between two wet cells (v pole faces closed)."""
    wet = np.ones((6, 8), bool); wet[2, 3] = False
    um = np.concatenate([wet[:, -1:] & wet[:, :1], wet[:, :-1] & wet[:, 1:], wet[:, -1:] & wet[:, :1]], 1)
    vm = np.concatenate([np.zeros((1, 8), bool), wet[:-1] & wet[1:], np.zeros((1, 8), bool)], 0)
    return wet, um.astype(float), vm.astype(float)


def test_oras5_currents_match_the_trainer_faces_to_centres():
    """The ORAS5 side must equal the trainer's own centres -> faces (``day_to_fields``, closed faces
    zero) -> centres on every cell it keeps, and keep every wet cell when ORAS5 is complete."""
    from legoesm.training.oras5_ocean import NLEV, day_to_fields
    wet, um, vm = _land_grid()
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4 * NLEV + 1, 6, 8))
    a[:, ~wet] = np.nan
    out, _ = day_to_fields(a, np.repeat(wet[..., None], NLEV, -1), um, vm)
    for name, k in (("u0", 2), ("v0", 3)):
        got, ok = P.oras5_faces_centred(name, a[k * NLEV], um, vm)
        want = P.centred(name, out[name[0]][..., 0])
        assert ok[wet].all()
        np.testing.assert_allclose(got[ok & wet], want[ok & wet], rtol=1e-12, atol=1e-14)


def test_oras5_currents_drop_cells_next_to_missing_data_across_open_faces_only():
    wet, um, vm = _land_grid()
    x = np.ones((6, 8)); x[~wet] = np.nan
    x[4, 5] = np.nan                       # wet cell without ORAS5 data
    _, ok = P.oras5_faces_centred("u0", x, um, vm)
    assert not ok[4, 4] and not ok[4, 6] and ok[2, 2]   # [2,2] borders land across a closed face
    c, _ = P.oras5_faces_centred("u0", np.ones((6, 8)), um, vm)
    assert c[2, 2] == 0.5                  # closed face counts as zero, as in the model


def _member(path, days, requested):
    z = np.zeros((days, 2, 2), np.float32)
    np.savez(path, lat=np.zeros(2), sigma=1e-3, params="{}", requested_days=requested,
             T0=z, S0=z, u0=z, v0=z, eta=z, T100=z)


def test_analysis_refuses_single_member_and_incomplete_ensembles(tmp_path):
    import pytest
    _member(tmp_path / "ens_2010-01-01_m00.npz", 40, 40)
    with pytest.raises(SystemExit, match=">= 2 distinct members"):
        P.main(["--ens-dir", str(tmp_path), "--store", str(tmp_path), "--out", str(tmp_path / "o")])
    _member(tmp_path / "ens_2010-01-01_m01.npz", 30, 40)
    _member(tmp_path / "ens_2010-01-01_m00.npz", 30, 40)   # equally truncated still refused
    with pytest.raises(SystemExit, match="incomplete"):
        P.main(["--ens-dir", str(tmp_path), "--store", str(tmp_path), "--out", str(tmp_path / "o")])


def test_grad_rows_survive_non_finite_gradients(tmp_path):
    f = tmp_path / "log.out"
    f.write_text("[bulk] sample 0 (2001-01-01) days 30 loss nan raw-space grad {'A_h': nan, 'K_v': -inf}\n")
    d, g = P.grad_rows([f])[0]
    assert d == 30 and not np.isfinite(g)
