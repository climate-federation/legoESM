"""MPAS NH core: the MPAS-A (Wicker-Skamarock) time split, ``ws_rk3``.

With the horizontal acoustics in the substeps (#3028), the default SSP-RK3
split has an inviscid total-energy error of FIRST order in the large step
and independent of the substep count: the Shu-Osher blends are third order
only for forward-Euler stages, and the slow tendency is added once before
the substeps.  ``ws_rk3`` (stages from time n over dt/3, dt/2, dt, slow
tendency in every substep, as MPAS-A atm_srk3) leaves only the error of the
substeps, which falls with the substep length.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import pytest

from tests.atmosphere.nonhydrostatic.test_mpas_nh_energy_closure import _change
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a


def _drift(integrator, n_sub, dt=6.0, t_end=120.0):
    """|E(t_end)/E(0) - 1|, flat, inviscid, no fixers (NumPy exact energy)."""
    model, state = _tc2a(3, 12, chain_h0=0.0, cfg={
        "outer_integrator": integrator, "n_acoustic_substeps": n_sub,
        "water_vapour_slot": None, "condensate_slots": ()})
    s = state
    for _ in range(round(t_end / dt)):
        s = model.step(s, dt)
    return abs(_change(model, state, s))


def test_ssp_rk3_energy_error_is_first_order_in_the_large_step():
    """The defect ws_rk3 removes: halving dt halves it, more substeps do not."""
    e = _drift("ssp_rk3", 12), _drift("ssp_rk3", 24), _drift("ssp_rk3", 12, dt=3.0)
    assert 0.9 < e[0] / e[1] < 1.1, e
    assert 1.8 < e[0] / e[2] < 2.2, e


def test_ws_rk3_energy_error_falls_with_the_substep():
    e = _drift("ws_rk3", 12), _drift("ws_rk3", 24), _drift("ws_rk3", 12, dt=3.0)
    assert 1.8 < e[0] / e[1] < 2.2, e            # O(dt / n_substeps)
    assert 1.8 < e[0] / e[2] < 2.2, e
    assert e[0] < 0.2 * _drift("ssp_rk3", 12), e


def test_ws_rk3_refuses_a_substep_count_that_is_not_a_multiple_of_6():
    model, state = _tc2a(2, 6, cfg={"outer_integrator": "ws_rk3",
                                    "n_acoustic_substeps": 10})
    with pytest.raises(ValueError, match="divisible by 6"):
        model.step(state, 6.0)
