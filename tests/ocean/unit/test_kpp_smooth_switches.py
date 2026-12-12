"""Smooth forms of five KPP switches on model state, and two gradient-conditioning
forms of the boundary-layer depth search (``n2_floor_width``, ``crossing_weight_floor``,
``crossing_linear_interp``: LMD94 linear interpolation of the crossing depth)
(RULE 5).

``KPPConfig.conv_n2_width``, ``bl_edge_width``, ``nonlocal_gate_width``,
``stability_branch_width`` and ``zeta_join_width`` replace a hard ``where`` by a C2 quintic ramp of that half-width; width 0.0 is the
hard switch (the ``KPPConfig`` default).  Per switch:
* the hard limit reproduces the scheme before these fields existed (reference
  arrays generated from commit c22831be3a by ``gen_kpp_ref``, stored in
  ``_kpp_smooth_switch_reference.py``);
* the gap of the smooth form at the PROPOSED width to the hard limit is pinned per
  fixture column (PROPOSED is what OceanBench selects; the KPPConfig default stays
  hard until the default question is decided);
* the derivative through the switch is finite, non-zero and passes ``check_grads``.
Plus the budget: the non-local term sums to zero over each column for any width.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.physics.vertical_mixing.config import KPPConfig
from legoesm.ocean.physics.vertical_mixing.kpp import kpp_vertical_mixing
from legoesm.ocean.vertical import create_ocean_z_star

jax.config.update("jax_enable_x64", True)

NLEV = 12
FIELDS = ("K_v", "A_v", "dT_dt", "dS_dt")
SWITCHES = ("conv_n2_width", "bl_edge_width", "nonlocal_gate_width", "stability_branch_width",
            "zeta_join_width", "n2_floor_width", "crossing_weight_floor", "crossing_linear_interp")
# PROVISIONAL widths OceanBench selects (pending the vote / user default question).
PROPOSED = {"conv_n2_width": 4e-6, "bl_edge_width": 0.3, "nonlocal_gate_width": 4e-8,
            "stability_branch_width": 4e-8, "zeta_join_width": 0.2,
            "n2_floor_width": 1e-8, "crossing_weight_floor": 0.01, "crossing_linear_interp": True}
# which input the switch reads: temperature profile (N^2, h_bl) or surface buoyancy flux
DRIVER = {"conv_n2_width": "dT", "bl_edge_width": "dT", "nonlocal_gate_width": "dB",
          "stability_branch_width": "dB", "zeta_join_width": "dTau",
          "n2_floor_width": "dT", "crossing_weight_floor": "dT", "crossing_linear_interp": "dT"}
_RHO0, _ALPHA, _BETA = 1026.0, 2.0e-4, 7.6e-4
_B_F = (4.0e-8, -6.0e-8, 3.0e-9, 5.0e-7, -3.0e-7)


def columns(dT=0.0, dB=0.0, dTau=0.0):
    """Five columns: convecting with a deep inversion, stably forced, weakly forced, and
    one each above the |B_f| floor (strongly unstable / strongly stable)."""
    z_coord = create_ocean_z_star(n_levels=NLEV, H_max=60.0)
    k = jnp.arange(NLEV, dtype=jnp.float64)
    T = jnp.stack([20.0 - 0.05 * k + 0.4 * (k > 7), 20.0 - 0.3 * k, 20.0 - 0.02 * k,
                   20.0 - 0.01 * k, 20.0 - 0.2 * k]) + dT
    S = jnp.stack([35.0 + 0.0 * k, 35.0 + 0.01 * k, 35.0 - 0.002 * k, 35.0 + 0.0 * k,
                   35.0 + 0.005 * k])
    u = jnp.stack([0.10 - 0.005 * k, 0.05 + 0.0 * k, 0.20 - 0.015 * k, 0.05 - 0.002 * k,
                   0.15 - 0.01 * k])
    v = jnp.zeros_like(u)
    rho = _RHO0 * (1.0 - _ALPHA * (T - 20.0) + _BETA * (S - 35.0))
    n = T.shape[0]
    return dict(
        u=u, v=v, T=T, S=S, rho=rho, eta=jnp.zeros(n), z_coord=z_coord, jacobian=jnp.ones(n),
        tau_x=jnp.array([0.05, 0.10, 0.02, 0.01, 0.2]) + dTau, tau_y=jnp.zeros(n),
        B_f=jnp.array(_B_F) + dB,
        Q_sfc_T=jnp.array([-2.0e-5, 3.0e-5, -1.5e-6, -2.5e-4, 1.5e-4]),
        Q_sfc_S=jnp.array([1.0e-6, -2.0e-6, 1.0e-7, 2.0e-6, -1.0e-6]),
    )


@pytest.fixture(autouse=True)
def _fp64_policy():
    """The default precision policy evaluates the EOS in float32, whose 1e-7 density
    quantum is a staircase finite differences cannot resolve: run under fp64."""
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


def run(cfg, **over):
    assert get_policy() == PrecisionPolicy.fp64(), "run KPP fixtures under the fp64 policy"
    c = columns(**over)
    out = _kpp(c, cfg)
    return {f: getattr(out, f) for f in FIELDS}, c


def _kpp(c, cfg):
    return kpp_vertical_mixing(c["u"], c["v"], c["T"], c["S"], c["rho"], c["eta"], c["z_coord"],
                              c["jacobian"], cfg, g=constants.g, tau_x=c["tau_x"], tau_y=c["tau_y"],
                              B_f=c["B_f"], Q_sfc_T=c["Q_sfc_T"], Q_sfc_S=c["Q_sfc_S"],
                              apply_diffusion=False)


HARD = {s: 0.0 for s in SWITCHES}
OLD_BF_FLOOR = float(np.finfo(np.float32).eps)   # the |B_f| floor before 2026-11-19


def test_default_is_hard():
    assert all(getattr(KPPConfig(), s) == 0.0 for s in SWITCHES)


def test_buoyancy_flux_floor_default_and_old_value():
    """New default 1e-12; the old float32-eps floor is reproduced by the test below."""
    assert KPPConfig().bf_floor == 1e-12
    with pytest.raises(ValueError, match="bf_floor"):
        run(KPPConfig(bf_floor=0.0))
    old, _ = run(KPPConfig(bf_floor=OLD_BF_FLOOR))
    new, _ = run(KPPConfig())
    assert not np.allclose(np.asarray(old["K_v"]), np.asarray(new["K_v"]))   # the floor binds


def test_hard_limit_reproduces_the_parent_commit():
    """All switches hard and the old |B_f| floor reproduce c22831be3a."""
    from tests.ocean.unit._kpp_smooth_switch_reference import PARENT
    out, _ = run(KPPConfig(**HARD, bf_floor=OLD_BF_FLOOR, bl_search_wet_only=False))
    for f in FIELDS:
        np.testing.assert_allclose(np.asarray(out[f]), np.asarray(PARENT[f]), rtol=1e-13,
                                   atol=1e-18, err_msg=f)


@pytest.mark.parametrize("switch", SWITCHES)
def test_smooth_gap_is_the_recorded_one(switch):
    from tests.ocean.unit._kpp_smooth_switch_reference import PROPOSED_GAP
    hard, _ = run(KPPConfig(**HARD))
    soft, _ = run(KPPConfig(**{**HARD, switch: PROPOSED[switch]}))
    moved = False
    for f in FIELDS:
        gap = np.abs(np.asarray(soft[f]) - np.asarray(hard[f])).max(axis=-1)   # per column
        want = np.asarray(PROPOSED_GAP[switch][f])
        np.testing.assert_allclose(gap, want, rtol=1e-6, atol=1e-12, err_msg=f"{switch} {f}")
        moved |= bool((want > 1e-12).any())
    assert moved, f"{switch}: the fixture never crosses this switch"


@pytest.mark.parametrize("switch", SWITCHES)
def test_gradient_through_the_switch(switch):
    cfg = KPPConfig(**{**HARD, switch: PROPOSED[switch]})
    # perturb what the switch reads: T profile [K], B_f [1e-8 m^2/s^3] or wind stress [1e-3 Pa]
    scale = {"dT": lambda d: dict(dT=d * jnp.linspace(1.0, -1.0, NLEV)),
             "dB": lambda d: dict(dB=1e-8 * d),
             "dTau": lambda d: dict(dTau=1e-3 * d)}[DRIVER[switch]]

    def loss(c, d):
        o, _ = run(c, **scale(d))
        return (jnp.sum(o["K_v"]) + jnp.sum(o["A_v"])
                + 1e12 * jnp.sum(o["dT_dt"] ** 2 + o["dS_dt"] ** 2))

    g_soft = float(jax.grad(lambda d: loss(cfg, d))(0.0))
    assert np.isfinite(g_soft) and g_soft != 0.0
    check_grads(lambda d: loss(cfg, d), (0.0,), order=1, modes=("rev",), eps=1e-4, rtol=2e-3)
    g_hard = float(jax.grad(lambda d: loss(KPPConfig(**HARD), d))(0.0))
    assert g_soft != g_hard, switch   # the smooth form carries a derivative the hard one drops


@pytest.mark.parametrize("width", (0.0, 1e-9, 1e-8, 1e-6))
def test_nonlocal_term_sums_to_zero_over_the_column(width):
    """RULE 0: the non-local term only redistributes heat and salt inside each column, for
    any smoothing width (a weight applied per level instead of per column breaks this)."""
    smooth = {s: (width if s in ("nonlocal_gate_width", "stability_branch_width") else
                  PROPOSED[s] if width else 0.0) for s in SWITCHES}
    out, c = run(KPPConfig(**smooth))
    dz = np.asarray(c["z_coord"].dz_ref)
    for f in ("dT_dt", "dS_dt"):
        t = np.asarray(out[f])
        assert np.abs(t).max() > 0.0
        col = (t * dz).sum(-1)
        scale = (np.abs(t) * dz).sum(-1)
        assert np.all(np.abs(col) <= 1e-13 * scale + 1e-30), (f, width, col, scale)


def test_stability_blend_is_continuous_at_zero_buoyancy_flux():
    """The signed |B_f| floor flips zeta at B_f = 0; the smooth blend must not jump there."""
    cfg = KPPConfig(stability_branch_width=PROPOSED["stability_branch_width"])
    lo, _ = run(cfg, dB=-jnp.array(_B_F) - 1e-18)
    hi, _ = run(cfg, dB=-jnp.array(_B_F) + 1e-18)
    for f in ("K_v", "A_v"):
        np.testing.assert_allclose(np.asarray(hi[f]), np.asarray(lo[f]), rtol=1e-9, atol=1e-15,
                                   err_msg=f)


def test_n2_floor_is_finite_for_strongly_unstable_n2_in_float32():
    """No cancellation in the smooth positive part of N^2: finite value and gradient in fp32."""
    set_policy(PrecisionPolicy())   # default (float32 compute) policy for this test
    cfg = KPPConfig(n2_floor_width=PROPOSED["n2_floor_width"])
    c = columns()
    c = {k: (v.astype(jnp.float32) if hasattr(v, "dtype") and v.dtype == jnp.float64 else v)
         for k, v in c.items()}

    def f(d):
        T = c["T"] + d * jnp.linspace(1.0, -1.0, NLEV, dtype=jnp.float32) * 50.0
        rho = (_RHO0 * (1.0 - _ALPHA * (T - 20.0) + _BETA * (c["S"] - 35.0))).astype(jnp.float32)
        return jnp.sum(_kpp(dict(c, T=T, rho=rho), cfg).K_v)

    v, g = jax.value_and_grad(f)(jnp.float32(1.0))   # strongly inverted columns (N^2 ~ -1e-2)
    assert np.isfinite(float(v)) and np.isfinite(float(g))


@pytest.mark.parametrize("smooth", (False, True))
def test_low_buoyancy_flux_floor_is_finite_in_float32(smooth):
    """bf_floor = 1e-12 m^2/s^3 under the float32 policy: no division by zero, no NaN or inf
    in K_v/A_v/tendencies or in their gradient, for B_f exactly 0, under and above the floor,
    and for (near-)zero wind stress."""
    set_policy(PrecisionPolicy())
    widths = {s: PROPOSED[s] for s in SWITCHES} if smooth else {}
    cfg = KPPConfig(bf_floor=1e-12, **widths)
    c = columns()
    c = {k: (v.astype(jnp.float32) if hasattr(v, "dtype") and v.dtype == jnp.float64 else v)
         for k, v in c.items()}
    c["tau_x"] = jnp.array([0.0, 1e-6, 0.02, 0.01, 0.2], jnp.float32)
    base = jnp.array([0.0, -1e-13, 1e-13, 1e-12, -1e-9], jnp.float32)

    def f(scale):
        out = _kpp(dict(c, B_f=base * scale), cfg)
        return sum(jnp.sum(getattr(out, k) ** 2) for k in FIELDS), out

    (v, out), g = jax.value_and_grad(f, has_aux=True)(jnp.float32(1.0))
    for k in FIELDS:
        assert np.all(np.isfinite(np.asarray(getattr(out, k)))), k
    assert np.isfinite(float(v)) and np.isfinite(float(g))


def _bl_depth(cfg, z_coord, **over):
    from legoesm.ocean.physics.vertical_mixing.kpp import _EPS, _boundary_layer_depth
    c = columns(**over)
    ust = jnp.sqrt(jnp.sqrt(c["tau_x"] ** 2 + c["tau_y"] ** 2 + _EPS) / 1026.0)
    return _boundary_layer_depth(c["rho"], c["T"], c["S"], c["u"], c["v"], z_coord, c["jacobian"],
                                 ust, c["B_f"], cfg)


def _partial(H):
    from legoesm.ocean.vertical import create_partial_cell_coordinate
    return create_partial_cell_coordinate(create_ocean_z_star(n_levels=NLEV, H_max=60.0),
                                          jnp.asarray(H, jnp.float64))


def test_bl_search_wet_only_keeps_the_boundary_layer_above_the_seabed():
    H = [10.0, 12.0, 60.0, 3.0, 60.0]
    zc = _partial(H)
    z = np.asarray(jnp.cumsum(zc.dz_ref) - 0.5 * zc.dz_ref)
    deepest = np.array([z[np.asarray(zc.is_active)[i]].max() for i in range(5)])
    old = np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=False), zc))
    new = np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=True), zc))
    assert np.all(new <= deepest + 1e-12)
    assert np.any(old > deepest + 1.0), "fixture never puts the old boundary layer below the seabed"
    # all-wet columns are unchanged
    np.testing.assert_array_equal(new[[2, 4]], old[[2, 4]])


def test_bl_search_wet_only_ignores_dry_values():
    """Changing T below the seabed must not move h (codex/GLM review, 2026-11-19).
    With crossing_linear_interp, the only form in which dry values could enter h
    (without it a dry weight moves h to a fixed level depth, caught by the
    above-the-seabed test)."""
    interp = True
    zc = _partial([10.0, 12.0, 60.0, 3.0, 60.0])
    wet = np.asarray(zc.is_active)
    cfg = KPPConfig(bl_search_wet_only=True, crossing_linear_interp=interp)
    assert wet[:, 0].all(), "the mixing below references level 0, which must be wet"
    T = columns()["T"]
    # Well-mixed wet part (no wet crossing in the shelf columns), so a dry level
    # would be the crossing if it carried weight; then perturb only dry T.
    mixed = jnp.where(jnp.asarray(wet), T[:, :1] - T, 0.0)
    dry = jnp.asarray(np.where(wet, 0.0, 1.0)) * jnp.linspace(-3.0, 3.0, NLEV)
    a = np.asarray(_bl_depth(cfg, zc, dT=mixed))
    b = np.asarray(_bl_depth(cfg, zc, dT=mixed + dry))
    np.testing.assert_array_equal(a, b)


def test_bl_search_wet_only_is_exact_when_every_level_is_wet():
    zc = _partial([60.0] * 5)
    np.testing.assert_array_equal(np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=True), zc)),
                                  np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=False), zc)))


def test_bl_search_wet_only_is_the_default_and_the_old_search_is_reachable():
    """Default ON since 2026-11-19 (user ruling); False reproduces the all-levels search."""
    assert KPPConfig().bl_search_wet_only is True
    zc = _partial([10.0, 12.0, 60.0, 3.0, 60.0])
    np.testing.assert_array_equal(np.asarray(_bl_depth(KPPConfig(), zc)),
                                  np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=True), zc)))
    assert not np.array_equal(np.asarray(_bl_depth(KPPConfig(), zc)),
                              np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=False), zc)))


def test_bl_search_wet_only_without_is_active_is_all_wet():
    """Plain z* (no is_active): every level is wet, so ON equals the all-levels search."""
    zc = create_ocean_z_star(n_levels=NLEV, H_max=60.0)
    np.testing.assert_array_equal(np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=True), zc)),
                                  np.asarray(_bl_depth(KPPConfig(bl_search_wet_only=False), zc)))


def test_bl_search_wet_only_gradient():
    zc = _partial([60.0, 12.0, 60.0, 8.0, 60.0])
    f = lambda d: jnp.sum(_bl_depth(KPPConfig(bl_search_wet_only=True), zc,
                                    dT=d * jnp.linspace(1.0, -1.0, NLEV)))
    g = float(jax.grad(f)(0.0))
    assert np.isfinite(g)
    check_grads(f, (0.0,), order=1, modes=("rev",), eps=1e-4, rtol=2e-3)


def test_nonlocal_detach_h_bl_keeps_the_forward_and_cuts_only_the_gradient():
    """Budget: the flag touches no value, so heat and salt (the non-local term sums to
    zero over the column) are unchanged bit for bit; only d(dT_dt)/dT loses the h_bl path."""
    assert KPPConfig().nonlocal_detach_h_bl is False
    base, det = KPPConfig(**PROPOSED), KPPConfig(**PROPOSED, nonlocal_detach_h_bl=True)
    a, c = run(base)
    b, _ = run(det)
    for f in FIELDS:
        np.testing.assert_array_equal(np.asarray(a[f]), np.asarray(b[f]))
    dz = np.asarray(c["z_coord"].dz_ref)
    for f in ("dT_dt", "dS_dt"):
        t = np.asarray(b[f])
        assert np.abs(t).max() > 0.0
        assert np.all(np.abs((t * dz).sum(-1)) <= 1e-13 * (np.abs(t) * dz).sum(-1) + 1e-30)

    def top_tendency(d, cfg):   # warm level 1 by d: moves h_bl, hence G(z / h_bl)
        T = c["T"].at[:, 1].add(d)
        rho = _RHO0 * (1.0 - _ALPHA * (T - 20.0) + _BETA * (c["S"] - 35.0))
        return jnp.sum(_kpp(c | {"T": T, "rho": rho}, cfg).dT_dt[:, 0])

    g0, g1 = (float(jax.grad(top_tendency)(0.0, cfg)) for cfg in (base, det))
    assert np.isfinite(g0) and np.isfinite(g1)
    assert abs(g0 - g1) > 1e-3 * abs(g0), (g0, g1)   # fails if the stop_gradient is removed
