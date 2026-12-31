"""Smooth forms of five KPP switches on model state, and three forms that condition the
gradient of the "legacy" boundary-layer depth search (``n2_floor_width``,
``crossing_weight_floor``, ``crossing_linear_interp``: LMD94 linear interpolation of the
crossing depth) (RULE 5).

``KPPConfig.conv_n2_width``, ``bl_edge_width``, ``nonlocal_gate_width``,
``stability_branch_width`` and ``zeta_join_width`` replace a hard ``where`` by a C2 quintic
ramp of that half-width; 0.0 is the hard switch (the default).  Per switch:
* the default reproduces the scheme before these fields existed (HARD_REF, from main
  e014c0558d);
* the gap of the smooth form at the width OceanBench selects to the hard scheme is pinned
  per fixture column;
* the derivative through the switch is finite, non-zero and passes ``check_grads``.
Plus the budget (the non-local term sums to zero over each column for any width), the
refusals, and OCEANBENCH: with main's closure options set to those of the first
OceanBench trainings, the scheme gives the output of their code (abd92b3274).
References: ``_kpp_smooth_switch_reference.py``, written by
``_gen_kpp_smooth_switch_reference.py``.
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
# Widths of the OceanBench trainings up to abd92b3274 (in-situ N^2).  The gap and gradient
# tests use them as shapes; the convective width for the adiabatic N^2 has its own test below.
PROPOSED = {"conv_n2_width": 4e-6, "bl_edge_width": 0.3, "nonlocal_gate_width": 4e-8,
            "stability_branch_width": 4e-8, "zeta_join_width": 0.2,
            "n2_floor_width": 1e-8, "crossing_weight_floor": 0.01, "crossing_linear_interp": True}
# which input the switch reads: temperature profile (N^2, h_bl) or surface buoyancy flux
# main's options that give the KPP physics of the OceanBench trainings up to abd92b3274
OCEANBENCH = {"n2_mode": "insitu_signed", "vt2_velocity_scale": "column",
              "monin_obukhov_limit": False, "crossing_sharpness": 5.0, **PROPOSED}
DRIVER = {"conv_n2_width": "dT", "bl_edge_width": "dT", "nonlocal_gate_width": "dB",
          "stability_branch_width": "dB", "zeta_join_width": "dTau",
          "n2_floor_width": "dT", "crossing_weight_floor": "dT", "crossing_linear_interp": "dT"}
_RHO0, _ALPHA, _BETA = 1026.0, 2.0e-4, 7.6e-4
_B_F = (4.0e-8, -6.0e-8, 3.0e-9, 5.0e-7, -3.0e-7)


def columns(dT=0.0, dB=0.0, dTau=0.0):
    """Five columns: convecting with a deep inversion, stably forced, weakly forced, and
    one each strongly unstable / strongly stable."""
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


def test_default_is_hard():
    assert not any(getattr(KPPConfig(), s) for s in SWITCHES)


@pytest.mark.parametrize("name, over", (("HARD_REF", {}), ("OCEANBENCH_REF", OCEANBENCH)))
def test_output_equals_the_reference_code(name, over):
    from tests.ocean.unit import _kpp_smooth_switch_reference as R
    out, _ = run(KPPConfig(**over))
    for f in FIELDS:
        np.testing.assert_allclose(np.asarray(out[f]), np.asarray(getattr(R, name)[f]),
                                   rtol=1e-12, atol=1e-18, err_msg=f)


@pytest.mark.parametrize("over, match", (
    ({"bl_edge_width": -0.1}, "bl_edge_width"), ({"conv_n2_width": float("nan")}, "conv_n2_width"),
    ({"crossing_linear_interp": "false"}, "crossing_linear_interp"),
    ({"bld_structure": "cvmix", "n2_floor_width": 1e-8}, "does not read"),
    ({"bld_structure": "cvmix", "crossing_linear_interp": True}, "does not read"),
    ({"gradient_surrogates": True, "bl_edge_width": 0.3}, "same switch"),
    ({"gradient_surrogates": True, "conv_n2_width": 4e-6}, "same switch")))
def test_settings_that_are_invalid_or_would_be_ignored_are_refused(over, match):
    with pytest.raises(ValueError, match=match):
        run(KPPConfig(**over))


@pytest.mark.parametrize("switch", SWITCHES)
def test_smooth_gap_is_the_recorded_one(switch):
    from tests.ocean.unit._kpp_smooth_switch_reference import PROPOSED_GAP
    hard, _ = run(KPPConfig())
    soft, _ = run(KPPConfig(**{switch: PROPOSED[switch]}))
    moved = False
    for f in FIELDS:
        gap = np.abs(np.asarray(soft[f]) - np.asarray(hard[f])).max(axis=-1)   # per column
        want = np.asarray(PROPOSED_GAP[switch][f])
        np.testing.assert_allclose(gap, want, rtol=1e-6, atol=1e-12, err_msg=f"{switch} {f}")
        moved |= bool((want > 1e-12).any())
    assert moved, f"{switch}: the fixture never crosses this switch"


@pytest.mark.parametrize("switch", SWITCHES)
def test_gradient_through_the_switch(switch):
    cfg = KPPConfig(**{switch: PROPOSED[switch]})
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
    g_hard = float(jax.grad(lambda d: loss(KPPConfig(), d))(0.0))
    assert g_soft != g_hard, switch   # the smooth form carries a derivative the hard one drops


def test_convective_width_of_the_trainer_leaves_stable_water_alone():
    """The trainer's width with the adiabatic N^2: water of N^2 near 1e-6 s^-2 (2000 m) is mixed as
    by the hard switch, near 1e-7 s^-2 the switch acts and carries the right gradient."""
    from scripts.run.train_ocean_wb_physics import KPP_TRAIN_WIDTHS
    w = KPP_TRAIN_WIDTHS["conv_n2_width"]
    k = jnp.arange(NLEV, dtype=jnp.float64)

    def mixing(cfg, slope):
        c = columns()                       # a stratified top keeps the boundary layer shallow
        T = jnp.where(k < 4, 20.0 - 0.3 * k, 19.1 - slope * (k - 3)) * jnp.ones((5, 1))
        S = jnp.full_like(T, 35.0)
        return _kpp({**c, "T": T, "S": S, "rho": _RHO0 * (1.0 - _ALPHA * (T - 20.0)),
                     "u": 0.0 * T, "v": 0.0 * T}, cfg).K_v[1, 6:]
    hard, soft = KPPConfig(), KPPConfig(conv_n2_width=w)
    np.testing.assert_array_equal(mixing(soft, 4e-3), mixing(hard, 4e-3))
    weak = 3e-4
    assert float(jnp.max(mixing(soft, weak) - mixing(hard, weak))) > 0.01
    check_grads(lambda d: jnp.sum(mixing(soft, weak * (1.0 + d))), (0.0,), order=1, modes=("rev",),
                eps=1e-5, rtol=2e-3)


@pytest.mark.parametrize("width", (0.0, 1e-9, 1e-8, 1e-6))
def test_nonlocal_term_sums_to_zero_over_the_column(width):
    """RULE 0: the non-local term only redistributes heat and salt inside each column, for
    any smoothing width (a weight applied per level instead of per column breaks this)."""
    smooth = {s: (width if s in ("nonlocal_gate_width", "stability_branch_width") else
                  PROPOSED[s]) for s in SWITCHES} if width else {}
    out, c = run(KPPConfig(**smooth))
    dz = np.asarray(c["z_coord"].dz_ref)
    for f in ("dT_dt", "dS_dt"):
        t = np.asarray(out[f])
        assert np.abs(t).max() > 0.0
        col = (t * dz).sum(-1)
        scale = (np.abs(t) * dz).sum(-1)
        assert np.all(np.abs(col) <= 1e-13 * scale + 1e-30), (f, width, col, scale)


@pytest.mark.parametrize("actual", (True, False))
def test_stability_blend_is_continuous_at_zero_buoyancy_flux(actual):
    """No jump at B_f = 0, also with the legacy floor, which flips the sign of zeta there."""
    cfg = KPPConfig(stability_branch_width=PROPOSED["stability_branch_width"],
                    actual_buoyancy_flux=actual)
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
def test_weak_buoyancy_flux_is_finite_in_float32(smooth):
    """Float32 policy: no NaN or inf in K_v/A_v/tendencies or in their gradient, for B_f
    zero and very small and for (near-)zero wind stress."""
    set_policy(PrecisionPolicy())
    widths = {s: PROPOSED[s] for s in SWITCHES} if smooth else {}
    cfg = KPPConfig(**widths)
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


def test_interpolated_depth_ignores_values_below_the_sea_floor():
    """With crossing_linear_interp a dry level could enter h through its own depth."""
    zc = _partial([10.0, 12.0, 60.0, 3.0, 60.0])
    wet = np.asarray(zc.is_active)
    cfg = KPPConfig(crossing_linear_interp=True)
    T = columns()["T"]
    # Well-mixed wet part (no wet crossing in the shelf columns), so a dry level would be the
    # crossing if it carried weight; then perturb only dry T.
    mixed = jnp.where(jnp.asarray(wet), T[:, :1] - T, 0.0)
    dry = jnp.asarray(np.where(wet, 0.0, 1.0)) * jnp.linspace(-3.0, 3.0, NLEV)
    np.testing.assert_array_equal(np.asarray(_bl_depth(cfg, zc, dT=mixed)),
                                  np.asarray(_bl_depth(cfg, zc, dT=mixed + dry)))
