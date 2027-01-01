"""Moisture enters the spectral PE buoyancy (CAM-EUL virtual temperature).

User rule: moisture always enters buoyancy.  CAM-EUL (Collins et al. 2004,
NCAR/TN-464, sec. 3.1) integrates the hydrostatic geopotential and forms the
PGF ``R T_v grad ln p`` and the conversion ``kappa T_v omega / p`` with
``T_v = T (1 + (R_v/R_d - 1) q_v)``.

1. ``q_v = 0`` (or no tracers) is BITWISE the dry path.
2. A moist anomaly at equal T changes the divergence tendency by exactly
   ``-lap(dPhi)`` with ``dPhi`` the SB81 integral of ``R_d (T_v - T)``
   (independently re-assembled here) -- zero if the T_v term is reverted.
3. The omega-alpha conversion carries T_v: ``dT`` changes by
   ``kappa (T_v - T) omega / p``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis_3d, sh_synthesis_3d
from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralPEConfig,
    isothermal_rest_state_spectral,
    spectral_pe_tendencies,
    _compute_sigma_dot_gaussian,
    _compute_omega_gaussian,
)

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="spectral tests need JAX_ENABLE_X64=1",
)

_CFG = SpectralPEConfig(hyperdiff_coeff=0.0, fix_mass=False,
                        dealiasing_fraction=0.0)
_EPSV = constants.R_v / constants.R_d - 1.0


def _state(grid, coord, *, flow=True, topo=True):
    phis = None
    if topo:
        phis = 1500.0 * constants.g * jnp.exp(
            -((grid.lat2d - 0.4) ** 2 + (grid.lon2d - 2.0) ** 2) / 0.4 ** 2)
    st = isothermal_rest_state_spectral(grid, coord, phis=phis,
                                        perturbation_amplitude=0.0)
    if flow:
        ls = np.asarray(grid.ls)
        vor, div, T = st.vor_hat.data, st.div_hat.data, st.T_hat.data
        for n_t, amp in ((2, 5e-6), (4, 3e-6)):
            idx = int(np.argmax(ls == n_t))
            vor = vor.at[idx, :].set(amp)
            div = div.at[idx, :].set(0.5 * amp)
            T = T.at[idx, :].add(2.0)
        st = st._replace(vor_hat=st.vor_hat.replace(data=vor),
                         div_hat=st.div_hat.replace(data=div),
                         T_hat=st.T_hat.replace(data=T))
    return st


def _qv(grid, nlev):
    # low-level moist anomaly varying with latitude (non-trivial gradient)
    prof = jnp.linspace(0.0, 1.0, nlev) ** 3
    return (0.016 * jnp.cos(grid.lat2d) ** 2)[..., None] * prof


def _fields(t):
    return [t.vor_hat.data, t.div_hat.data, t.T_hat.data, t.lnps_hat.data]


@pytest.mark.parametrize("hybrid", [False, True])
def test_q0_is_bitwise_dry(hybrid):
    grid = create_gaussian_grid(21)
    coord = standard_hybrid_levels(8) if hybrid else create_sigma_coordinate(8)
    st = _state(grid, coord)
    dry = spectral_pe_tendencies(st, grid, coord, _CFG)
    zero = jnp.zeros((grid.n_lat, grid.n_lon, 8))
    q0 = spectral_pe_tendencies(st._replace(tracers={"q_v": zero}),
                                grid, coord, _CFG)
    for a, b in zip(_fields(dry), _fields(q0)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_moist_anomaly_changes_geopotential_by_tv_increment():
    """Rest, isothermal, uniform p_s: d(div)/dt moist - dry = -lap(dPhi)."""
    grid = create_gaussian_grid(21)
    nlev = 8
    coord = create_sigma_coordinate(nlev)
    st = _state(grid, coord, flow=False, topo=False)
    qv = _qv(grid, nlev)
    dry = spectral_pe_tendencies(st._replace(tracers={"q_v": 0.0 * qv}),
                                 grid, coord, _CFG)
    wet = spectral_pe_tendencies(st._replace(tracers={"q_v": qv}),
                                 grid, coord, _CFG)
    T = sh_synthesis_3d(grid, st.T_hat.data)
    dTv = T * _EPSV * qv
    # Independent SB81 assembly of dPhi (Phi_s unchanged):
    # dPhi_k = R_d [sum_{k'>k} dTv_k' ln_ratio_k' + alpha_k dTv_k]
    d = constants.R_d * dTv * coord.ln_ratio
    below = jnp.cumsum(d[..., ::-1], axis=-1)[..., ::-1] - d
    dPhi = below + coord.alpha * constants.R_d * dTv
    expect = -grid.lap[:, None] * sh_analysis_3d(grid, dPhi)
    got = wet.div_hat.data - dry.div_hat.data
    scale = float(jnp.max(jnp.abs(expect)))
    assert scale > 1e-12, "vacuous: no moist geopotential signal"
    np.testing.assert_allclose(np.asarray(got), np.asarray(expect),
                               atol=1e-9 * scale, rtol=0)
    # buoyant (lighter) moist column: larger thickness -> higher Phi
    assert float(jnp.min(dPhi)) >= 0.0 and float(jnp.max(dPhi)) > 10.0


def test_conversion_term_uses_tv():
    """Divergent flow, uniform p_s: dT moist - dry = kappa dTv omega / p, and
    one uniform heating rate, the energy the truncation of this grid-scale
    flow makes (the tendency returns it), small beside the term."""
    grid = create_gaussian_grid(21)
    nlev = 8
    coord = create_sigma_coordinate(nlev)
    st = _state(grid, coord, flow=True, topo=False)
    qv = _qv(grid, nlev)
    dry = spectral_pe_tendencies(st._replace(tracers={"q_v": 0.0 * qv}),
                                 grid, coord, _CFG)
    wet = spectral_pe_tendencies(st._replace(tracers={"q_v": qv}),
                                 grid, coord, _CFG)
    T = sh_synthesis_3d(grid, st.T_hat.data)
    div = sh_synthesis_3d(grid, st.div_hat.data)
    p_s = jnp.exp(sh_synthesis_3d(grid, st.lnps_hat.data[:, None])[..., 0])
    sdot, Dtot = _compute_sigma_dot_gaussian(div, coord)
    dps = -p_s * Dtot[..., 0] / (1.0 - coord.sigma_half[0])
    omega = _compute_omega_gaussian(sdot, p_s, dps, coord)
    p = p_s[..., None] * coord.sigma_full
    expect = sh_analysis_3d(grid, constants.kappa * T * _EPSV * qv * omega / p)
    got = wet.T_hat.data - dry.T_hat.data
    scale = float(jnp.max(jnp.abs(expect)))
    assert scale > 1e-12
    uniform = jnp.mean((got - expect)[0])
    assert abs(uniform) < 0.01 * scale
    np.testing.assert_allclose(np.asarray(got.at[0].add(-uniform)), np.asarray(expect),
                               atol=1e-6 * scale, rtol=0)


def test_condensate_loading_in_geopotential():
    """q_c loads: d(div)/dt moist - dry = -lap(dPhi), dPhi the SB81 integral
    of R_d (T_rho - T), T_rho = T (1 - q_c) (density temperature)."""
    grid = create_gaussian_grid(21)
    nlev = 8
    coord = create_sigma_coordinate(nlev)
    st = _state(grid, coord, flow=False, topo=False)
    qc = 0.2 * _qv(grid, nlev)
    z = 0.0 * qc
    dry = spectral_pe_tendencies(st._replace(tracers={"q_v": z, "q_c": z}), grid, coord, _CFG)
    wet = spectral_pe_tendencies(st._replace(tracers={"q_v": z, "q_c": qc}), grid, coord, _CFG)
    T = sh_synthesis_3d(grid, st.T_hat.data)
    dT = -T * qc
    d = constants.R_d * dT * coord.ln_ratio
    below = jnp.cumsum(d[..., ::-1], axis=-1)[..., ::-1] - d
    dPhi = below + coord.alpha * constants.R_d * dT
    expect = -grid.lap[:, None] * sh_analysis_3d(grid, dPhi)
    scale = float(jnp.max(jnp.abs(expect)))
    assert scale > 1e-12 and float(jnp.min(dPhi)) < -1.0
    np.testing.assert_allclose(np.asarray(wet.div_hat.data - dry.div_hat.data),
                               np.asarray(expect), atol=1e-9 * scale, rtol=0)
