"""RCEMIP plane restart loader (``scripts/run/rce_checkpoint.py``) never
deletes condensate (#2812, #2813) and refuses mass-without-number (#2814).

Budget asserted per restart path, x64, on a REAL plane state:
  water   W = sum(rho dz (q_v + q_c + q_r + q_i + q_s + q_g))
  energy  E = sum(rho dz (c_vd T + L_v q_v - L_f q_ice))
with ``T`` recomputed from each state's LIVE EOS (cells are fixed volumes, so
internal energy is ``c_vd T``; the plane microphysics bridge's
``dtheta = L dq/(c_pd Pi)`` is ``dT = L dq/c_vd`` at fixed density).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts" / "run")):
    if p not in sys.path:
        sys.path.insert(0, p)

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.core.tracers import N_INACT_PACKED_SLOT  # noqa: E402

RTOL = 1e-12  # VOTED (author/GLM/codex), x64 round-off


def _m():
    import run_rcemip_plane
    return run_rcemip_plane


def _state(n_tracers, nlev=20):
    m = _m()
    hc = m.create_height_coordinate(
        nlev, H=33_000.0, p_sfc=101_480.0,
        theta_ref_fn=lambda z: m._rcemip_theta_profile(z, T_sfc=300.0),
    )
    grid = m.create_plane_grid(nx=4, ny=4, nlev=nlev, dx=4000.0, dy=4000.0)
    state = m._build_rcemip_initial_state(
        grid, hc, theta_noise_amp=0.0, n_tracers=n_tracers)
    return state, hc


def _cloudy(state):
    """Put a few g/kg of every condensate species (and numbers) in the state,
    plus a small advective undershoot, so every slot carries water."""
    tr = state.tracers.data
    nlev = tr.shape[2]
    prof = jnp.exp(-((jnp.arange(nlev) - nlev / 3) / 3.0) ** 2)
    rng = np.random.default_rng(0)
    for k in range(1, min(tr.shape[-1], 6)):
        q = 1e-3 * k * prof * (1 + rng.random(tr.shape[:3]))
        tr = tr.at[..., k].set(q)
    tr = tr.at[0, 0, 0, 1].set(-1e-7)  # signed undershoot is conserved too
    for k in range(6, tr.shape[-1]):
        tr = tr.at[..., k].set(1e6 * prof)
    return state._replace(tracers=state.tracers.replace(data=tr))


def _budget(state, hc, mass_slots=None):
    m = _m()
    T, _, _, rho = m.live_thermo(state, hc)
    tr = state.tracers.data
    n = tr.shape[-1]
    slots = tuple(range(min(n, 6))) if mass_slots is None else tuple(k for k in mass_slots if k < n)
    q_tot = sum(tr[..., k] for k in slots)
    q_ice = sum((tr[..., k] for k in slots if k >= 3),
                jnp.zeros_like(tr[..., 0]))
    w = rho * hc.dz
    W = float(jnp.sum(w * q_tot))
    E = float(jnp.sum(w * (constants.c_vd * T
                           + constants.L_v * tr[..., 0]
                           - constants.L_f * q_ice)))
    return W, E


def _roundtrip(tmp_path, n_ckpt, n_tmpl, **kw):
    import rce_checkpoint
    src, hc = _state(n_ckpt)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=False)
    tmpl, _ = _state(n_tmpl)
    out, step, t_s = rce_checkpoint.load(
        path, tmpl, hc=hc, has_snow_number=n_tmpl == 11, **kw)
    assert (step, t_s) == (7, 42.0)
    return src, out, hc


def _assert_closes(src, out, hc):
    W0, E0 = _budget(src, hc)
    W1, E1 = _budget(out, hc)
    np.testing.assert_allclose(W1, W0, rtol=RTOL)
    np.testing.assert_allclose(E1, E0, rtol=RTOL)


def test_reset_condensate_returns_water_and_heat(tmp_path):
    """#2812: Morrison -> Morrison with --restart-reset-condensate."""
    src, out, hc = _roundtrip(tmp_path, 11, 11, reset_condensate=True)
    tr = np.asarray(out.tracers.data)
    assert np.all(tr[..., 1:] == 0.0)
    assert float(jnp.max(src.theta_prime.data - out.theta_prime.data)) > 1.0
    _assert_closes(src, out, hc)


def test_truncation_returns_ice_to_vapour(tmp_path):
    """#2813: Morrison checkpoint into a 3-slot Kessler/Sundqvist state."""
    src, out, hc = _roundtrip(tmp_path, 11, 3)
    np.testing.assert_array_equal(np.asarray(out.tracers.data[..., 1:3]),
                                  np.asarray(src.tracers.data[..., 1:3]))
    _assert_closes(src, out, hc)


def test_same_layout_is_exact_copy(tmp_path):
    src, out, hc = _roundtrip(tmp_path, 11, 11)
    np.testing.assert_array_equal(np.asarray(out.tracers.data),
                                  np.asarray(src.tracers.data))
    np.testing.assert_array_equal(np.asarray(out.theta_prime.data),
                                  np.asarray(src.theta_prime.data))


def test_single_to_double_moment_without_flag_raises(tmp_path):
    """#2814: Kessler checkpoint resumed under Morrison, no flag."""
    with pytest.raises(ValueError, match="zero number"):
        _roundtrip(tmp_path, 3, 11)


def test_single_to_double_moment_seed_numbers_keeps_mass(tmp_path):
    src, out, hc = _roundtrip(tmp_path, 3, 11, seed_numbers=True)
    _assert_closes(src, out, hc)
    q_r = np.asarray(src.tracers.data[..., 2])
    N_r = np.asarray(out.tracers.data[..., 7])
    assert np.all(N_r[q_r > 0] > 0.0)
    np.testing.assert_allclose(N_r, np.clip(q_r, 0.0, None) / 1.0e-8,
                               rtol=RTOL)


def test_slot_9_mismatch_with_snow_requires_condensate_reset(tmp_path):
    import rce_checkpoint
    src, hc = _state(11)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=True)
    tmpl, _ = _state(11)
    for seed_numbers in (False, True):
        with pytest.raises(ValueError, match="snow mass with no snow number.*"
                           "--restart-reset-condensate"):
            rce_checkpoint.load(
                path, tmpl, hc=hc, has_n_inact=False, has_snow_number=True,
                seed_numbers=seed_numbers)
    out, _, _ = rce_checkpoint.load(
        path, tmpl, hc=hc, has_n_inact=False, has_snow_number=True,
        reset_condensate=True)
    assert np.all(np.asarray(out.tracers.data[..., 1:]) == 0)
    _assert_closes(src, out, hc)


def test_slot_9_mismatch_without_snow_number_slot_preserves_snow_mass(tmp_path):
    import rce_checkpoint
    tmpl, hc = _state(10)
    src = _cloudy(tmpl)
    src_tr = src.tracers.data
    assert np.any(src_tr[..., 4] != 0)
    assert np.any(src_tr[..., N_INACT_PACKED_SLOT] != 0)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=True)
    out, _, _ = rce_checkpoint.load(
        path, tmpl, hc=hc, has_n_inact=False, has_snow_number=False,
        reset_condensate=False)
    np.testing.assert_array_equal(out.tracers.data[..., 4], src_tr[..., 4])
    np.testing.assert_array_equal(out.tracers.data[..., N_INACT_PACKED_SLOT], 0)
    _assert_closes(src, out, hc)


def test_unstamped_checkpoint_loads_into_nuclei_layout(tmp_path):
    n_tmpl = _m().microphysics_n_tracers("icon_cloudice2mom")
    assert n_tmpl == N_INACT_PACKED_SLOT + 1
    src, out, _ = _roundtrip(
        tmp_path, 11, n_tmpl, has_n_inact=True,
        reset_condensate=False, seed_numbers=False)
    tr = out.tracers.data
    np.testing.assert_array_equal(tr[..., N_INACT_PACKED_SLOT], 0)
    np.testing.assert_array_equal(tr[..., :N_INACT_PACKED_SLOT],
                                  src.tracers.data[..., :N_INACT_PACKED_SLOT])


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
def test_option_checkpoint_roundtrip_and_zero_fills_missing_names(tmp_path, scheme, variant, lwf):
    import rce_checkpoint
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig, SeifertBehengConfig,
    )
    from legoesm.core.tracers import option_tracer_slots

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
    slots = option_tracer_slots(cfg)
    state, hc = _state(max(slots.values()) + 1)
    state = _cloudy(state)
    tr = state.tracers.data
    for slot in slots.values():
        tr = tr.at[..., slot].set(float(slot))
    state = state._replace(tracers=state.tracers.replace(data=tr))

    path = rce_checkpoint.save(tmp_path, 1, 1.0, state, microphysics=scheme,
                               option_slots=slots)
    restored, step, time = rce_checkpoint.load(
        path, state, hc=hc, has_snow_number=False, microphysics=scheme,
        auto_reset_condensate=True, option_slots=slots)
    assert (step, time) == (1, 1.0)
    for saved, loaded in zip(jax.tree.leaves(state), jax.tree.leaves(restored)):
        np.testing.assert_array_equal(loaded, saved)

    if lwf:
        dry_slots = option_tracer_slots(cfg._replace(seifert_beheng=SeifertBehengConfig(variant=variant)))
        dry, _ = _state(max(dry_slots.values()) + 1)
        with pytest.raises(ValueError, match="option tracers.*qgl.*qhl"):
            rce_checkpoint.load(path, dry, hc=hc, has_snow_number=False, option_slots=dry_slots)
        old_icon = state._replace(tracers=state.tracers.replace(data=tr[..., :14]))
        old_icon_path = rce_checkpoint.save(
            tmp_path, 3, 3.0, old_icon, microphysics=scheme, option_slots=dry_slots)
        restored, _, _ = rce_checkpoint.load(
            old_icon_path, state, hc=hc, has_snow_number=False, microphysics=scheme,
            auto_reset_condensate=True, option_slots=slots)
        np.testing.assert_array_equal(restored.tracers.data[..., :14], tr[..., :14])
        np.testing.assert_array_equal(restored.tracers.data[..., 14:], 0.0)

    # Same base water and number tracers in a pre-option checkpoint.
    old = state._replace(tracers=state.tracers.replace(data=tr[..., :9]))
    old_path = rce_checkpoint.save(tmp_path, 2, 2.0, old, microphysics=scheme)
    restored, step, time = rce_checkpoint.load(
        old_path, state, hc=hc, has_snow_number=False, microphysics=scheme,
        auto_reset_condensate=True, option_slots=slots)
    assert (step, time) == (2, 2.0)
    np.testing.assert_array_equal(restored.tracers.data[..., :9], tr[..., :9])
    np.testing.assert_array_equal(restored.tracers.data[..., 9:], 0.0)
    np.testing.assert_array_equal(restored.theta_prime.data, state.theta_prime.data)


@pytest.mark.parametrize("n_ckpt,present,lost", [
    (9, (4, 5), "snow"), (9, (5,), "graupel"), (10, (4, 5), "graupel"),
    (6, (5,), "graupel")])
def test_mass_without_its_number_is_refused(tmp_path, n_ckpt, present, lost):
    """#3007: a narrower checkpoint resumed under two-moment snow/graupel."""
    import rce_checkpoint
    src, hc = _state(n_ckpt)
    src = _cloudy(src)
    tr = src.tracers.data
    for slot in {4, 5} - set(present):
        tr = tr.at[..., slot].set(0)
    src = src._replace(tracers=src.tracers.replace(data=tr))
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src)
    tmpl, _ = _state(11)
    with pytest.raises(ValueError, match=f"{lost} mass with no {lost} number"):
        rce_checkpoint.load(path, tmpl, hc=hc, has_snow_number=True, seed_numbers=True)
    out, _, _ = rce_checkpoint.load(
        path, tmpl, hc=hc, has_snow_number=True, reset_condensate=True)
    _assert_closes(src, out, hc)


@pytest.mark.parametrize("kept,lost", [(4, "snow"), (5, "graupel")])
def test_stamped_nuclei_file_with_mass_but_no_number_is_refused(tmp_path, kept, lost):
    """Slot 9 of a stamped file holds ice nuclei: it is cut off, and the mass it
    leaves without a number is refused on the same path as an unstamped file."""
    import rce_checkpoint
    src, hc = _state(11)
    src = _cloudy(src)
    tr = src.tracers.data.at[..., 9 - kept].set(0)     # the other one of q_s, q_g
    src = src._replace(tracers=src.tracers.replace(data=tr))
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=True)
    tmpl, _ = _state(11)
    with pytest.raises(ValueError, match=f"{lost} mass with no {lost} number"):
        rce_checkpoint.load(path, tmpl, hc=hc, has_snow_number=True)


def test_stamped_checkpoint_without_snow_loads_into_snow_number_layout(tmp_path):
    import rce_checkpoint
    src, _ = _state(11)
    src = _cloudy(src)
    tr = src.tracers.data.at[..., 4:6].set(0)  # q_s, q_g
    src = src._replace(tracers=src.tracers.replace(data=tr))
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=True)
    tmpl, _ = _state(11)
    out, _, _ = rce_checkpoint.load(
        path, tmpl, has_n_inact=False, has_snow_number=True, reset_condensate=False)
    np.testing.assert_array_equal(out.tracers.data[..., N_INACT_PACKED_SLOT], 0)


def test_condensate_mass_slots_precede_nuclei_slot():
    import rce_checkpoint
    mass_slots = rce_checkpoint._LIQUID_SLOTS + rce_checkpoint._ICE_SLOTS
    assert all(slot < N_INACT_PACKED_SLOT for slot in mass_slots)


def test_dropping_condensate_without_hc_raises(tmp_path):
    import rce_checkpoint
    src, _ = _state(11)
    path = rce_checkpoint.save(tmp_path, 1, 1.0, _cloudy(src), has_n_inact=False)
    tmpl, _ = _state(3)
    with pytest.raises(ValueError, match="needs hc"):
        rce_checkpoint.load(path, tmpl, has_snow_number=False)


def test_budget_plot_measures_the_fixed_loader():
    sys.path.insert(0, str(REPO / "scripts" / "plot"))
    import plot_rce_checkpoint_budget as plot
    rows = plot.measure(str(REPO / "scripts" / "run" / "rce_checkpoint.py"))
    for _, dW, _, W, _ in rows:
        assert abs(dW) <= RTOL * W


def test_evaporation_below_eos_floor_raises(tmp_path):
    """Cooling a cell to the EOS temperature floor would be clipped silently."""
    import rce_checkpoint
    src, hc = _state(11)
    tr = src.tracers.data.at[0, 0, -1, 3].set(0.5)  # 500 g/kg ice aloft
    src = src._replace(tracers=src.tracers.replace(data=tr))
    path = rce_checkpoint.save(tmp_path, 1, 1.0, src, has_n_inact=False)
    with pytest.raises(ValueError, match="EOS floor"):
        rce_checkpoint.load(
            path, _state(11)[0], hc=hc, has_snow_number=True, reset_condensate=True)


@pytest.mark.parametrize("scheme", ["morrison", "thompson", "seifert_beheng", "fast_sbm"])
def test_auto_reset_verified_same_scheme_preserves_every_field(tmp_path, scheme):
    import rce_checkpoint
    n = _m().microphysics_n_tracers(scheme)
    src, hc = _state(n)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=False,
                               microphysics=scheme)
    with np.load(path) as d:
        assert d["microphysics"].shape == ()
        assert d["microphysics"].item() == scheme
    out, step, t_s = rce_checkpoint.load(
        path, _state(n)[0], hc=hc, has_snow_number=n == 11,
        auto_reset_condensate=True, microphysics=scheme)
    assert (step, t_s) == (7, 42.0)
    assert np.any(np.asarray(src.tracers.data[..., 1:6]) > 0)
    assert np.any(np.asarray(src.tracers.data[..., 6:]) > 0)
    for field in rce_checkpoint._FIELDS:
        np.testing.assert_array_equal(getattr(out, field).data,
                                      getattr(src, field).data)
    _assert_closes(src, out, hc)


@pytest.mark.parametrize("saved_scheme,target,n_ckpt,n_tmpl", [
    (None, "morrison", 11, 11),  # legacy: equal slots do not prove identity
    ("", "morrison", 11, 11),
    ("", "", 11, 11),  # matching empty labels still do not establish identity
    (np.asarray(["morrison"]), "morrison", 11, 11),  # malformed nonscalar tag
    (b"morrison", "morrison", 11, 11),  # not the scalar Unicode identity written by save
    ("morrison", None, 11, 11),
    ("thompson", "seifert_beheng", 9, 9),  # distinct schemes, same slot count
    ("kessler", "morrison", 3, 11),
    ("morrison", "morrison", 9, 11),  # matching identity, mismatched layout
    ("morrison", "morrison", 11, 9),
])
def test_auto_reset_unverified_checkpoint_converts_conservatively(
        tmp_path, saved_scheme, target, n_ckpt, n_tmpl):
    import rce_checkpoint
    src, hc = _state(n_ckpt)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=False,
                               microphysics=saved_scheme)
    out, _, _ = rce_checkpoint.load(
        path, _state(n_tmpl)[0], hc=hc, has_snow_number=n_tmpl == 11,
        auto_reset_condensate=True, microphysics=target)
    assert np.all(np.asarray(out.tracers.data[..., 1:]) == 0)
    assert float(jnp.max(src.theta_prime.data - out.theta_prime.data)) > 1.0
    _assert_closes(src, out, hc)


def test_explicit_reset_overrides_verified_continuation(tmp_path):
    import rce_checkpoint
    src, hc = _state(11)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, has_n_inact=False,
                               microphysics="morrison")
    out, _, _ = rce_checkpoint.load(
        path, _state(11)[0], hc=hc, has_snow_number=True, microphysics="morrison",
        auto_reset_condensate=True, reset_condensate=True)
    assert np.all(np.asarray(out.tracers.data[..., 1:]) == 0)
    _assert_closes(src, out, hc)


def test_budget_plot_shows_same_scheme_preservation():
    sys.path.insert(0, str(REPO / "scripts" / "plot"))
    import plot_rce_checkpoint_budget as plot
    rows = plot.measure(str(REPO / "scripts" / "run" / "rce_checkpoint.py"))
    label, dW, dE, W, dC = rows[-1]
    assert "verified" in label
    assert W > 0
    assert (dW, dE, dC) == (0.0, 0.0, 0.0)
    # Planted old-policy path resets a nonzero condensate inventory.
    assert rows[0][4] < -1.0


@pytest.mark.parametrize("reset,target", [(True, "p3"), (False, "kessler")])
def test_p3_restart_resets_only_declared_water(tmp_path, reset, target):
    import rce_checkpoint
    from legoesm.atmosphere.physics.microphysics.config import condensate_mass_slots
    src, hc = _state(9)
    src = _cloudy(src)  # nonzero slots 4/5 must not become vapour or latent heat
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src, microphysics="p3")
    out, _, _ = rce_checkpoint.load(
        path, _state(9 if reset else 3)[0], hc=hc, has_snow_number=False,
        reset_condensate=reset, auto_reset_condensate=True, microphysics=target)
    slots = (0,) + condensate_mass_slots("p3")
    for before, after in zip(_budget(src, hc, slots), _budget(out, hc, slots)):
        np.testing.assert_allclose(after, before, rtol=RTOL)
    np.testing.assert_array_equal(out.tracers.data[..., 1:], 0.0)


@pytest.mark.parametrize("saved,target", [("p3", "morrison"), ("morrison", "p3")])
def test_p3_restart_scheme_change_requires_reset(tmp_path, saved, target):
    import rce_checkpoint
    src, hc = _state(9)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, _cloudy(src), microphysics=saved)
    with pytest.raises(ValueError, match="rime"):
        rce_checkpoint.load(path, src, hc=hc, has_snow_number=False,
                            microphysics=target)


@pytest.mark.parametrize("reset,auto", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("stamp", [None, "", b"p3", np.asarray(["p3"]), "unknown", 7])
def test_p3_restart_refuses_ambiguous_unstamped_slots(tmp_path, reset, auto, stamp):
    import rce_checkpoint
    src, hc = _state(9)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, _cloudy(src), microphysics=stamp)
    with pytest.raises(ValueError, match="source microphysics identity"):
        rce_checkpoint.load(path, src, hc=hc, has_snow_number=False,
                            microphysics="p3", reset_condensate=reset,
                            auto_reset_condensate=auto)
