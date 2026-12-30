"""WB training mode ``sfno_full`` (user-approved 2026-11-09): an SFNO replaces
the whole atmosphere, one 6 h state -> state step (tiny T10/L8 grid)."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from tests.ml.test_scale_build_spectral_core import _cfg, _synthetic_carry

NLEV = 8
N_STATE = 4 * NLEV + 2


def _yml(flux=False, **extra):
    y = {"n_lat": 32, "n_lon": 64, "nlev": NLEV,
         "spectral": {"n_max": 10, "spectral_filter_strength": 0.01,
                      "spectral_filter_order": 8},
         "loss": {}, "learned_position_embedding": True,
         "sfno_full": {"clip_q_width_kg_kg": 1.0e-7, "step_hours": 6,
                       "filter_lnps": False, "predicts": "state"}}
    if flux:
        y.update(era5_surface_fluxes=True, era5_flux_climatology=True)
    y.update(extra)
    return y


def _build(yml):
    from legoesm.training.scale_build import build_mode_components
    return build_mode_components(_cfg("sfno_full"), yml)


def _stats(grid, sigma, n=3):
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, compute_sfno_full_norm_stats)
    ics = [carry_to_spectral_state(_ic(grid, k), grid) for k in range(n)]
    return compute_sfno_full_norm_stats(ics, grid, sigma)


def _ic(grid, k):
    """A non-zonal state with terrain: a zonally symmetric, flat fixture
    excites only the m = 0 modes and leaves the terrain input constant, so
    most weights would get no gradient by construction of the FIXTURE."""
    c = _synthetic_carry(grid, NLEV)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    wave = np.cos(lat) * (np.sin((k + 1) * lon + 0.3 * k)
                          + 0.5 * np.cos(3 * lon - 2 * lat))
    w3 = jnp.asarray(wave)[..., None]
    return c._replace(T=c.T + 0.5 * k + 2.0 * w3, u=c.u * (1.0 + 0.1 * k) + w3,
                      v=c.v + 0.5 * w3, q_v=c.q_v * (1.0 + 0.1 * w3),
                      phis=jnp.asarray(2000.0 * np.maximum(wave, 0.0)))


def _scales():
    from legoesm.atmosphere.physics.neural_physics import (
        NORM_SFC_FLUX_W_M2, NORM_SFC_STRESS_PA)
    from legoesm.training.wb_flux_climatology import FLUX_KEYS
    return np.asarray([NORM_SFC_STRESS_PA if key in ("sfc_tau_x", "sfc_tau_y")
                       else NORM_SFC_FLUX_W_M2 for key in FLUX_KEYS])


def _frames(grid, n_hours):
    """Frame k of channel c holds scale_c * (0.01 k + 0.1 c) in every column
    (O(1) after scaling, like real fluxes)."""
    ncol = int(grid.n_lat) * int(grid.n_lon)
    k = np.arange(n_hours + 1, dtype=np.float64)[:, None, None]
    ch = np.arange(7, dtype=np.float64)[None, :, None]
    v = _scales()[None, :, None] * (0.01 * k + 0.1 * ch)
    return jnp.asarray(np.broadcast_to(v, (n_hours + 1, 7, ncol)).copy())


def test_builder_dt_shapes_and_embedding():
    _, grid, sigma, params, mk, _, dt = _build(_yml())
    assert dt == 21600.0
    assert params.config.in_channels == N_STATE
    # No output for the surface geopotential (never read: a dead decoder row).
    assert params.config.out_channels == N_STATE - 1
    assert params.config.learned_position_embedding and params.pos_embed is not None
    assert params.config.residual_prediction is False
    mk.set_norm_stats(_stats(grid, sigma))
    out = mk(params).raw_multi(_ic(grid, 0), 1, 2, {})
    assert len(out) == 2
    ic = _ic(grid, 0)
    for o in out:
        assert o.T.shape == ic.T.shape and o.q_v.shape == ic.q_v.shape
        assert np.isfinite(np.asarray(o.T)).all()
        assert float(jnp.min(o.q_v)) >= 0.0


def _ff(frames, k=0):
    """A flux-on forcing dict: the frames plus the sample's start time."""
    return {"sfc_flux_frames": frames, "day_of_year": jnp.asarray(1.0 + k),
            "seconds_of_day": jnp.asarray(0.0)}


def test_flux_inputs_add_seven_flux_and_one_sunlight_channel_and_need_frames():
    _, grid, sigma, params, mk, _, _ = _build(_yml(flux=True))
    assert params.config.in_channels == N_STATE + 7 + 1
    mk.set_norm_stats(_stats(grid, sigma))
    out = mk(params).raw_multi(_ic(grid, 0), 1, 2, _ff(_frames(grid, 12)))
    assert np.isfinite(np.asarray(out[-1].T)).all()
    with pytest.raises(ValueError, match="do not cover"):
        mk(params).raw_multi(_ic(grid, 0), 1, 2, _ff(_frames(grid, 11)))
    with pytest.raises(ValueError, match="day_of_year"):
        mk(params).raw(_ic(grid, 0), 1, {"sfc_flux_frames": _frames(grid, 6)})
    with pytest.raises(ValueError, match="no sfc_flux_frames"):
        mk(params).raw(_ic(grid, 0), 1, {})


def test_flux_off_refuses_frames():
    _, grid, sigma, params, mk, _, _ = _build(_yml())
    mk.set_norm_stats(_stats(grid, sigma))
    with pytest.raises(ValueError, match="takes no flux input"):
        mk(params).raw(_ic(grid, 0), 1, {"sfc_flux_frames": _frames(grid, 6)})


def test_flux_channels_average_the_six_frames_of_the_step():
    from legoesm.atmosphere.physics.neural_physics import (
        NORM_SFC_FLUX_W_M2, NORM_SFC_STRESS_PA)
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.training.scale_build import sfno_full_flux_channels
    from legoesm.training.wb_flux_climatology import FLUX_KEYS

    # The stress planes are where the scale below expects them (Pa scale).
    assert FLUX_KEYS[2:4] == ("sfc_tau_x", "sfc_tau_y")
    grid = create_gaussian_grid(10)
    fr = _frames(grid, 18)
    for j in (0, 1, 2):
        got = np.asarray(sfno_full_flux_channels(
            fr, jnp.asarray(j), 6, grid.n_lat, grid.n_lon))
        assert got.shape == (int(grid.n_lat), int(grid.n_lon), 7)
        for c, key in enumerate(FLUX_KEYS):
            # frames 6j+1 .. 6j+6 -> mean hour 6j + 3.5; divided by the
            # channel's own scale (stresses 0.1 Pa, energy fluxes 100 W/m2).
            scale = (NORM_SFC_STRESS_PA if key in ("sfc_tau_x", "sfc_tau_y")
                     else NORM_SFC_FLUX_W_M2)
            raw = _scales()[c] * (0.01 * (6 * j + 3.5) + 0.1 * c)
            np.testing.assert_allclose(got[..., c], raw / scale, rtol=1e-12)


@pytest.mark.parametrize("bad, match", [
    (dict(era5_surface_fluxes=True), "climatology"),
    (dict(spectral={"n_max": 10, "dt": 1800.0}), "inert"),
    (dict(dt=300.0), "inert"),
    (dict(sfno_full={}), "clip_q_width_kg_kg"),
    (dict(sfno_full={"clip_q_width_kg_kg": -1.0, "step_hours": 6}), ">= 0"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "step_hours": 6}), "filter_lnps"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "step_hours": 6,
                     "filter_lnps": "no"}), "filter_lnps"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 3}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 30}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 9}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 12.0}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": True}), "step_hours"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 6}), "predicts"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 6, "predicts": "delta"}), "predicts"),
    (dict(sfno_full={"clip_q_width_kg_kg": 1.0e-7, "filter_lnps": False,
                     "step_hours": 6, "predicts": "change"}), "residual_normalize"),
    (dict(spectral_t_damping_pressure_surfaces=True), "silently inert"),
])
def test_deck_refusals(bad, match):
    with pytest.raises(ValueError, match=match):
        _build(_yml(**bad))


def test_no_filter_needs_no_lnps_choice():
    _build(_yml(spectral={"n_max": 10, "spectral_filter_strength": 0.0},
                sfno_full={"clip_q_width_kg_kg": 1.0e-7, "step_hours": 6,
                           "predicts": "state"}))


def test_old_decks_and_their_pinned_form_are_the_same_run():
    """A run started before ``filter_lnps`` and ``predicts`` existed resumes with
    its deck completed by what it did, and not with the other choice."""
    from legoesm.training.scale_build import deck_digest

    y = _yml()
    old = {**y, "sfno_full": {"clip_q_width_kg_kg": 1.0e-7, "step_hours": 6}}
    pinned = {**y, "sfno_full": {**old["sfno_full"], "filter_lnps": True,
                                 "predicts": "state"}}
    change = {**y, "sfno_full": {**pinned["sfno_full"], "predicts": "change"}}
    assert deck_digest(pinned) == deck_digest(old)
    assert len({deck_digest(d) for d in (old, y, change)}) == 3
    assert pinned["sfno_full"]["filter_lnps"] is True   # input not changed


def _change_yml(**spectral):
    """The deck of a network that predicts the change; sizes differ by layer
    and variable, the uppermost humidity below its floor."""
    lev = 1.0 + 0.1 * np.arange(NLEV)
    y = _yml(loss={"residual_normalize": True, "ps_resid_scale": 250.0,
                   "u_resid_scale_lev": (3.0 * lev).tolist(),
                   "v_resid_scale_lev": (2.0 * lev).tolist(),
                   "T_resid_scale_lev": lev.tolist(),
                   "q_resid_scale_lev": [1.0e-8] + (5.0e-4 * lev[1:]).tolist(),
                   "q_resid_scale_lev_floor": 1.0e-6})
    y["sfno_full"]["predicts"] = "change"
    y["spectral"].update(spectral)
    return y


def test_a_network_without_output_keeps_the_state():
    _, grid, sigma, params, mk, _, _ = _build(
        _change_yml(spectral_filter_strength=0.0))
    mk.set_norm_stats(_stats(grid, sigma))
    zero = eqx.tree_at(lambda p: (p.decoder.weight, p.decoder.bias), params,
                       replace_fn=jnp.zeros_like)
    first = mk(params).raw(_ic(grid, 0), 1, {})
    one, three = (mk(zero).raw(_ic(grid, 0), n, {}) for n in (1, 3))
    for k, tol in (("u", 1e-9), ("v", 1e-9), ("T", 1e-9), ("q_v", 1e-14),
                   ("p_s", 1e-6)):
        a, b, c = (np.asarray(getattr(s, k)) for s in (one, three, first))
        np.testing.assert_allclose(b, a, atol=tol, rtol=0)
        assert np.abs(c - a).max() > 1e3 * tol     # the random output does move it


def test_change_form_is_the_network_plus_its_input_with_a_rescaled_last_layer():
    """The form of the offline fits (output + input, both z-scored) and the
    deck's (output in units of the change) are one model."""
    from legoesm.atmosphere.dynamics.neural.sfno_pe import (
        SFNOPrimitiveEquationConfig, SFNOPrimitiveEquationModel)
    from legoesm.ml.sfno import SFNO
    from legoesm.training.neural_gcm_spectral import carry_to_spectral_state
    from legoesm.training.scale_build import _sfno_full_change_scale

    y = _change_yml()
    _, grid, sigma, params, _, _, dt = _build(y)
    st, scale = _stats(grid, sigma), _sfno_full_change_scale(y, NLEV)
    assert len(scale) == 4 * NLEV + 1 and scale[3 * NLEV] == 1.0e-6
    assert (scale[0], scale[NLEV], scale[2 * NLEV]) == (3.0, 2.0, 1.0)
    assert scale[-1] == pytest.approx(0.0025)
    unit = jnp.asarray(scale) / st.std[:len(scale)]

    def step(cfg, net, **kw):
        m = SFNOPrimitiveEquationModel(
            grid, sigma, SFNOPrimitiveEquationConfig(
                sfno_config=cfg, dt_sfno=dt, correct_mass=False,
                use_normalization=True, **kw), sfno_model=net, norm_stats=st)
        return m.step(carry_to_spectral_state(_ic(grid, 0), grid), dt)

    a = step(params.config, params, change_scale=scale)
    skip = params.config._replace(residual_prediction=True)
    net = eqx.tree_at(lambda p: (p.decoder.weight, p.decoder.bias),
                      SFNO(skip, grid, key=jax.random.PRNGKey(0)),
                      (params.decoder.weight * unit[:, None],
                       params.decoder.bias * unit))
    net = eqx.tree_at(lambda p: (p.encoder, p.blocks, p.pos_embed), net,
                      (params.encoder, params.blocks, params.pos_embed))
    b = step(skip, net)
    for p, q in ((a.T_hat, b.T_hat), (a.vor_hat, b.vor_hat),
                 (a.lnps_hat, b.lnps_hat)):
        p, q = (np.asarray(getattr(x, "data", x)) for x in (p, q))
        assert np.abs(p - q).max() <= 1e-5 * np.abs(q).max()
    with pytest.raises(ValueError, match="residual_prediction=False"):
        step(skip, net, change_scale=scale)
    for bad in (scale[:-1], (0.0,) + scale[1:], (float("nan"),) + scale[1:]):
        with pytest.raises(ValueError, match="positive finite"):
            step(params.config, params, change_scale=bad)


def test_weights_of_the_other_output_form_are_refused(tmp_path):
    """Both forms have the same arrays, so only the record beside the weights
    can tell them apart: in a resume, a start from other weights, the evaluation."""
    import importlib.util
    import pathlib

    from legoesm.training.scale_build import wb_sfno_full_norm_stats
    p = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/run_weatherbench_eval.py"
    spec = importlib.util.spec_from_file_location("_wbeval3", p)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    y = _change_yml()
    other = {**y, "loss": {**y["loss"], "ps_resid_scale": 251.0}}
    _, grid, sigma, _, change, _, _ = _build(y)
    state, resized = _build(_yml())[4], _build(other)[4]
    samples = [(_ic(grid, k), None, None) for k in range(3)]

    def stats(mk, folder, **kw):
        return wb_sfno_full_norm_stats(
            samples, grid, sigma, tmp_path / folder, rank=0, nproc=1,
            change_scale=mk.change_scale, **{"checkpoint": None, **kw})
    a, b = (tmp_path / d / "epoch_0000.eqx" for d in ("change", "state"))
    stats(change, "change"), stats(state, "state")
    stats(change, "change", checkpoint=a), stats(state, "state", checkpoint=b)
    stats(change, "next", init_from=str(a))
    stats(change, "next", checkpoint=tmp_path / "next" / "epoch_0000.eqx")
    assert ev.set_saved_norm_stats(change, grid, sigma, str(a))
    for mk, folder, ckpt, match in (
            (state, "change", a, "output the change"),
            (change, "state", b, "output the whole next state"),
            (resized, "change", a, "in other units")):
        for call in (lambda: stats(mk, folder, checkpoint=ckpt),
                     lambda: stats(mk, "third", init_from=str(ckpt)),
                     lambda: ev.set_saved_norm_stats(mk, grid, sigma, str(ckpt))):
            with pytest.raises(RuntimeError, match=match):
                call()
    assert not (tmp_path / "third").exists()


def test_change_form_gives_every_part_of_the_network_a_gradient():
    _, grid, sigma, params, mk, _, _ = _build(_change_yml())
    mk.set_norm_stats(_stats(grid, sigma))
    ic, tgt = _ic(grid, 0), _ic(grid, 1)

    def loss(p):
        out = mk(p).raw(ic, 2, {})
        return (jnp.mean((out.T - tgt.T) ** 2) + jnp.mean((out.u - tgt.u) ** 2)
                + jnp.mean((out.v - tgt.v) ** 2)
                + 1e6 * jnp.mean((out.q_v - tgt.q_v) ** 2)
                + 1e-6 * jnp.mean((out.p_s - tgt.p_s) ** 2))

    g = eqx.filter_grad(loss)(params)
    assert (np.abs(np.asarray(g.decoder.weight)).max(1) > 0).all()
    step = 1e-3 * g.decoder.weight / jnp.linalg.norm(g.decoder.weight)

    def at(s):
        return float(loss(eqx.tree_at(lambda p: p.decoder.weight, params,
                                      params.decoder.weight + s * step)))
    assert (at(1.0) - at(-1.0)) / 2 == pytest.approx(
        float(jnp.sum(g.decoder.weight * step)), rel=2e-2)


def test_learned_position_embedding_must_be_stated():
    y = _yml()
    del y["learned_position_embedding"]
    with pytest.raises(ValueError, match="learned_position_embedding"):
        _build(y)


def test_only_the_spectral_core():
    from types import SimpleNamespace

    from legoesm.training.scale_build import build_mode_components
    cfg = SimpleNamespace(mode="sfno_full", training_core="latlon", smoke=False,
                          multi_step_hours=(6,))
    with pytest.raises(ValueError, match="spectral training core"):
        build_mode_components(cfg, _yml())


def test_truncated_adjoint_refused():
    _, grid, sigma, params, mk, _, _ = _build(_yml())
    mk.set_norm_stats(_stats(grid, sigma))
    for call in (lambda s: s.raw(_ic(grid, 0), 1, {}, adjoint_steps=1),
                 lambda s: s.raw_multi(_ic(grid, 0), 1, 1, {}, adjoint_steps=1),
                 lambda s: s.raw_two_leg(s, _ic(grid, 0), 2, {}, 1)):
        with pytest.raises(ValueError, match="truncated adjoint"):
            call(mk(params))
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[2] / "scripts/run/train_weatherbench_scale.py"
    spec = importlib.util.spec_from_file_location("_wbtrain", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build_scale_config_from_args(["--mode", "sfno_full"]).mode == "sfno_full"
    with pytest.raises(SystemExit, match="sfno_full"):
        mod.build_scale_config_from_args(["--mode", "sfno_full", "--adjoint-steps", "1"])
    with pytest.raises(SystemExit):
        mod.build_scale_config_from_args(["--mode", "bogus"])


def test_norm_stats_unset_raises():
    _, grid, _, params, mk, _, _ = _build(_yml())
    mk(params)                       # the trainer's warm-up call: no stats yet
    with pytest.raises(RuntimeError, match="never set"):
        mk(params).raw(_ic(grid, 0), 1, {})


def test_split_norm_stats_match_single_process():
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, combine_channel_moments,
        compute_sfno_full_norm_stats)

    grid, sigma = create_gaussian_grid(10), create_sigma_coordinate(NLEV)
    ics = [carry_to_spectral_state(_ic(grid, k), grid) for k in range(5)]
    whole = compute_sfno_full_norm_stats(ics, grid, sigma)
    vec_b = []
    compute_sfno_full_norm_stats(ics[3:], grid, sigma,
                                 allgather=lambda v: (vec_b.append(v), v[None])[1])
    split = compute_sfno_full_norm_stats(
        ics[:3], grid, sigma, allgather=lambda v: jnp.stack([v, vec_b[0]]))
    np.testing.assert_allclose(np.asarray(split.mean), np.asarray(whole.mean),
                               rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(split.std), np.asarray(whole.std),
                               rtol=1e-10, atol=1e-15)
    # The pooled M2 keeps the between-part term (sum of M2s alone is wrong).
    n, mean, m2 = combine_channel_moments([2, 2], [[0.0], [2.0]], [[0.0], [0.0]])
    assert n == 4 and mean[0] == 1.0 and m2[0] == 4.0


def test_norm_stats_saved_and_reused(tmp_path):
    from legoesm.training.scale_build import wb_sfno_full_norm_stats
    _, grid, sigma, _, _, _, _ = _build(_yml())
    samples = [(_ic(grid, k), None, None) for k in range(3)]
    a = wb_sfno_full_norm_stats(samples, grid, sigma, tmp_path, checkpoint=None,
                                rank=0, nproc=1)
    assert (tmp_path / "norm_stats.npz").exists()
    b = wb_sfno_full_norm_stats(samples[:1], grid, sigma, tmp_path,
                                checkpoint=tmp_path / "epoch_0000.eqx",
                                rank=0, nproc=1)
    np.testing.assert_array_equal(np.asarray(a.mean), np.asarray(b.mean))
    with pytest.raises(RuntimeError, match="missing"):
        wb_sfno_full_norm_stats(samples, grid, sigma, tmp_path / "x",
                                checkpoint=tmp_path / "x/epoch_0000.eqx",
                                rank=0, nproc=1)


def test_a_run_from_other_weights_takes_their_norm_stats(tmp_path):
    from legoesm.training.scale_build import (
        norm_stats_crc32, wb_sfno_full_norm_stats)
    _, grid, sigma, _, _, _, _ = _build(_yml())
    samples = [(_ic(grid, k), None, None) for k in range(3)]
    old, new = tmp_path / "old", tmp_path / "new"
    a = wb_sfno_full_norm_stats(samples, grid, sigma, old, checkpoint=None,
                                rank=0, nproc=1)

    def start(ckpt, rank=0):
        return wb_sfno_full_norm_stats(samples[:1], grid, sigma, new, nproc=1,
                                       checkpoint=None, rank=rank, init_from=ckpt)
    start(str(old / "epoch_0003.eqx"), rank=1)
    assert not new.exists()
    b = start(str(old / "epoch_0003.eqx"))
    np.testing.assert_array_equal(np.asarray(a.std), np.asarray(b.std))
    assert norm_stats_crc32(new) == norm_stats_crc32(old)
    with pytest.raises(RuntimeError, match="missing"):
        start(str(tmp_path / "elsewhere" / "epoch_0003.eqx"))
    (old / "epoch_0003.frozen.json").write_text('{"norm_stats_crc32": -1}')
    with pytest.raises(RuntimeError, match="not the one these"):
        start(str(old / "epoch_0003.eqx"))


@pytest.mark.parametrize("manifest,weights", [
    ("epoch_0001.frozen.json", "epoch_0001.eqx"),
    ("epoch_0001.frozen.json", "epoch_0001_ema.eqx"),
    ("partial.json", "partial.e0002.s000300.eqx")])
def test_weights_refuse_another_runs_norm_stats(tmp_path, manifest, weights):
    """Another valid file of the same shape would silently change the inputs
    of the restored network, in a resume and in the evaluation alike."""
    import json

    from legoesm.core.normalization import save_normalization_stats
    from legoesm.training.scale_build import (
        norm_stats_crc32, wb_sfno_full_norm_stats)
    _, grid, sigma, _, _, _, _ = _build(_yml())
    st = _stats(grid, sigma)
    save_normalization_stats(st, tmp_path / "norm_stats.npz")
    (tmp_path / manifest).write_text(
        json.dumps({"norm_stats_crc32": norm_stats_crc32(tmp_path)}))

    def load():
        return wb_sfno_full_norm_stats(None, grid, sigma, tmp_path, rank=0,
                                       nproc=1, checkpoint=tmp_path / weights)
    np.testing.assert_array_equal(np.asarray(load().mean), np.asarray(st.mean))
    save_normalization_stats(st._replace(mean=st.mean + 1.0),
                             tmp_path / "norm_stats.npz")
    with pytest.raises(RuntimeError, match="not the one these weights"):
        load()


def test_gradient_access_gate_passes():
    from legoesm.ml.training import TrainingConfig, create_optimizer, make_lr_schedule
    from legoesm.training.data_parallel import build_dp_value_and_grad
    from legoesm.training.inert_params import gradient_access_gate
    from legoesm.training.losses import LossConfig
    from legoesm.training.scale_build import multi_lead_loss

    _, grid, sigma, params, mk, _, dt = _build(_yml(flux=True))
    mk.set_norm_stats(_stats(grid, sigma))
    cfg = LossConfig()
    samples = []
    for k in range(6):
        ic = _ic(grid, k)
        tg = _ic(grid, k + 1)._replace(phis=ic.phis)
        samples.append((ic, ((tg, {}),), _ff(_frames(grid, 6) * (1 + 0.1 * k), k)))
    arr, static = eqx.partition(params, eqx.is_inexact_array)

    def loss(a, s):
        ic, tg, f = s
        return multi_lead_loss(
            mk(eqx.combine(a, static)), ic, tg, f, n_segs=1, seg_steps=1,
            sigma_full=jnp.asarray(sigma.sigma_full), grid=grid, sigma=sigma,
            loss_config=cfg, lead_segs=(1,), diagnose_fn=None)
    tc = TrainingConfig(lr=3e-3, optimizer="adamw", warmup_steps=4,
                        total_steps=100, weight_decay=1e-5, grad_clip_norm=1.0)
    opt = create_optimizer(tc)
    vg = build_dp_value_and_grad(loss)
    rep = gradient_access_gate([(vg, s) for s in samples], [arr, opt.init(arr)],
                               opt, make_lr_schedule(tc), optimizer_name="adamw",
                               excluded=mk.gate_excluded(arr))
    assert rep["k"] >= 1


def test_eval_driver_accepts_sfno_full_and_loads_its_stats():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/run_weatherbench_eval.py"
    spec = importlib.util.spec_from_file_location("_wbeval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.build_eval_config_from_args(
        ["--config", "x.yaml", "--mode", "sfno_full", "--checkpoint", "c.eqx",
         "--out", "o.json"])
    assert cfg.mode == "sfno_full"
    assert "set_saved_norm_stats(make_run_seg, grid, sigma, cfg.checkpoint)" \
        in p.read_text()


def test_eval_loads_the_saved_stats_beside_the_checkpoint(tmp_path):
    import importlib.util
    import pathlib

    from legoesm.core.normalization import save_normalization_stats
    p = pathlib.Path(__file__).resolve().parents[2] / "scripts/validate/run_weatherbench_eval.py"
    spec = importlib.util.spec_from_file_location("_wbeval2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, grid, sigma, params, mk, _, _ = _build(_yml())
    ckpt = tmp_path / "epoch_0000_ema.eqx"
    with pytest.raises(RuntimeError, match="missing"):
        mod.set_saved_norm_stats(mk, grid, sigma, str(ckpt))
    st = _stats(grid, sigma)
    save_normalization_stats(st, tmp_path / "norm_stats.npz")
    assert mod.set_saved_norm_stats(mk, grid, sigma, str(ckpt))
    out = mk(params).raw(_ic(grid, 0), 1, {})   # stats set: rollout runs
    assert np.isfinite(np.asarray(out.T)).all()
    assert not mod.set_saved_norm_stats(lambda t: t, grid, sigma, str(ckpt))


def test_gradient_access_gate_passes_with_near_surface_head():
    """The deck's near-surface head trains through the predicted state's
    diagnosis (``lead_diagnose_fn``), as on the neural_gcm arm."""
    from evaluations.wb_forecast import diagnose_headline_fields
    from legoesm.ml.training import TrainingConfig, create_optimizer, make_lr_schedule
    from legoesm.training.data_parallel import build_dp_value_and_grad
    from legoesm.training.inert_params import gradient_access_gate
    from legoesm.training.losses import LossConfig
    from legoesm.training.neural_gcm_spectral import carry_to_spectral_state
    from legoesm.training.scale_build import lead_diagnose_fn, multi_lead_loss
    from tests.unit.test_near_surface_head import _scales

    i, o = _scales()
    lv = {"T": (280.0, 20.0), "u": (10.0, 10.0), "v": (0.0, 1.0),
          "q_v": (3e-3, 2e-3)}
    i = {**i, **{k: {"mean": [m] * 3, "std": [s] * 3} for k, (m, s) in lv.items()},
         "p_s": {"mean": 1.0e5, "std": 1.0e3}, "phis": {"mean": 0.0, "std": 1.0e3}}
    yml = _yml(near_surface_head={"seed": 0, "inputs": i, "outputs": o},
               loss={"w_t2m": 1.0, "w_u10": 1.0, "w_v10": 1.0})
    _, grid, sigma, params, mk, _, dt = _build(yml)
    assert hasattr(params, "head")
    mk.set_norm_stats(_stats(grid, sigma))
    ncol = int(grid.n_lat) * int(grid.n_lon)
    land = (jnp.arange(ncol) % 3 == 0).astype(jnp.float64)
    cfg = LossConfig(w_t2m=1.0, w_u10=1.0, w_v10=1.0, t2m_resid_scale=2.0,
                     u10_resid_scale=2.0, v10_resid_scale=2.0)
    samples = []
    for k in range(6):
        ic = _ic(grid, k)
        tg = _ic(grid, k + 1)._replace(phis=ic.phis)
        f = {"land_frac": land, "seconds_of_day": jnp.asarray(21600.0 * k)}
        sfc = {key: diagnose_headline_fields(carry_to_spectral_state(tg, grid),
                                             grid, sigma).fields[key] + 1.0 + k
               for key in ("t2m", "u10", "v10", "mslp")}
        samples.append((ic, ((tg, sfc),), f))
    arr, static = eqx.partition(params, eqx.is_inexact_array)

    def loss(a, s):
        p = eqx.combine(a, static)
        ic, tg, f = s
        return multi_lead_loss(
            mk(p), ic, tg, f, n_segs=1, seg_steps=1,
            sigma_full=jnp.asarray(sigma.sigma_full), grid=grid, sigma=sigma,
            loss_config=cfg, lead_segs=(1,),
            diagnose_fn=lead_diagnose_fn(diagnose_headline_fields, p, f, dt))
    tc = TrainingConfig(lr=3e-3, optimizer="adamw", warmup_steps=4,
                        total_steps=100, weight_decay=1e-5, grad_clip_norm=1.0)
    opt = create_optimizer(tc)
    rep = gradient_access_gate([(build_dp_value_and_grad(loss), s) for s in samples],
                               [arr, opt.init(arr)], opt, make_lr_schedule(tc),
                               optimizer_name="adamw",
                               excluded=mk.gate_excluded(arr))
    assert rep["k"] >= 1


def test_m0_imaginary_spectral_weights_are_dead_and_zero():
    """The imaginary spectral weights at m = 0 are zero at init and do not
    reach the output (perturbing them leaves the forward pass unchanged),
    which is what lets the gate exclude them."""
    from legoesm.ml.sfno_block import m0_imag_mask

    _, grid, _, params, mk, _, _ = _build(_yml())
    m0 = np.asarray(m0_imag_mask(grid))
    x = jax.random.normal(jax.random.PRNGKey(0),
                          (int(grid.n_lat), int(grid.n_lon), N_STATE))
    y0 = params(x, grid)
    bumped = params
    for i, b in enumerate(params.blocks):
        w = b.spectral_conv.weight_imag
        assert not np.asarray(w)[np.broadcast_to(m0, w.shape)].any()
        bumped = eqx.tree_at(lambda p, i=i: p.blocks[i].spectral_conv.weight_imag,
                             bumped, jnp.where(m0, 3.0, w))
    np.testing.assert_allclose(np.asarray(bumped(x, grid)), np.asarray(y0),
                               rtol=0, atol=1e-6)
    ex = mk.gate_excluded(eqx.filter(params, eqx.is_inexact_array))
    assert int(np.asarray(ex.blocks[0].spectral_conv.weight_imag).sum()) == \
        int(m0.sum()) * params.config.embed_dim ** 2


@pytest.mark.parametrize("hours", (6, 12, 18, 24))
def test_step_hours_sets_the_emulator_step_and_flux_window(hours):
    """The step is the deck's step_hours; one step reads that many hourly
    flux frames (user 2026-12-04: 6 h to one day)."""
    yml = _yml(flux=True)
    yml["sfno_full"] = dict(yml["sfno_full"], step_hours=hours)
    _, grid, sigma, params, mk, _, dt = _build(yml)
    assert dt == hours * 3600.0
    mk.set_norm_stats(_stats(grid, sigma))
    out = mk(params).raw(_ic(grid, 0), 1, _ff(_frames(grid, hours)))
    assert np.isfinite(np.asarray(out.T)).all()
    with pytest.raises(ValueError, match="do not cover"):
        mk(params).raw(_ic(grid, 0), 1, _ff(_frames(grid, hours - 1)))


def test_leads_must_be_whole_model_steps():
    from legoesm.training.scale_build import check_leads_on_model_step
    check_leads_on_model_step((24, 48), 86400.0)
    check_leads_on_model_step((6, 12, 24), 1800.0)
    for leads, dt in (((6,), 86400.0), ((12, 18), 43200.0), ((0,), 21600.0)):
        with pytest.raises(ValueError, match="whole number"):
            check_leads_on_model_step(leads, dt)
