"""ICON-AES radiation host layer (radiation/icon_aes_rad_host.py) vs the compiled ICON oracle.

The bitwise runs are subprocesses of the oracle's compare script with fixed XLA CPU flags, x64 and glibc's
pow / log / tanh / atan2 (.physics-validator/icon_oracle/aes_rrtmgp_host_recipe, RULES.md).  Tolerances: vote V53.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from legoesm.atmosphere.physics.radiation import icon_aes_rad_host as host  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "aes_rrtmgp_host_recipe"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
CFG = host.IconAesRadHostConfig()


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


@pytest.mark.parametrize("mode", [(), ("--eager",)])
def test_hard_form_is_bitwise_icon(mode):
    """Every banked output of the ported routines; the one named exception is an input of 5e-324 Pa at the
    0 Pa limit, which XLA flushes to zero."""
    r = _compare(*mode)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert ("RESULT hard port vs oracle: 1378/1379 arrays BITWISE, 1 bitwise except subnormal cells, 0 DIFFER; 156 "
            "arrays ICON leaves unwritten; 315 not output of a ported routine") in r.stdout, r.stdout[-3000:]
    assert "SUBNORMAL leaf_edge/clamp_plev/tgt: 1 cell(s), oracle [5.e-324], port [0.]" in r.stdout


def test_every_one_operation_mutant_is_caught():
    r = _compare("--mutants")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "missed: none" in r.stdout


def _column(n=3, k=5):
    p_half = jnp.asarray(np.linspace(100.0, 1.0e5, k + 1) * np.linspace(0.9, 1.0, n)[:, None])
    return p_half, 0.5 * (p_half[:, 1:] + p_half[:, :-1]), jnp.full((n, k), 260.0), jnp.full(n, 260.0)


def test_isothermal_column_keeps_its_temperature():
    p_half, p_full, T, T_sfc = _column()
    p_sfc, T_half = host.calculate_temperature_pressure(p_half, p_full, T, T_sfc)
    np.testing.assert_allclose(T_half, 260.0, rtol=1e-13)
    np.testing.assert_array_equal(p_sfc, p_half[:, -1])
    # one layer (not in the oracle fixtures): ICON extrapolates the top from the surface value it set before
    _, one = host.calculate_temperature_pressure(p_half[:, :2], p_full[:, :1], T[:, :1], T_sfc + 1.0)
    p, ph = p_full[:, 0], p_half[:, 1]
    np.testing.assert_allclose(one, jnp.stack([260.0 + p / (p - ph), T_sfc + 1.0], axis=1), rtol=1e-14)


def test_heating_closes_the_column_budget():
    """Sum over the layers = net flux entering at the top - net flux leaving at the surface."""
    rng = np.random.default_rng(0)
    dn, up = (jnp.asarray(300.0 * rng.random((4, 9))) for _ in range(2))
    f = host.reduce_icon(up, dn)
    np.testing.assert_allclose(host.radiative_heating(dn, up).sum(axis=1), f["nt_toa"] - f["nt_sfc"], rtol=0, atol=1e-11)
    warm = host.radiative_heating(jnp.asarray([[10.0, 4.0]]), jnp.zeros((1, 2)))
    assert float(warm[0, 0]) == 6.0                     # flux absorbed in the layer heats it


def test_missing_inputs_and_unknown_options_raise():
    _, p_full, _, _ = _column()
    q = jnp.full_like(p_full, 1.0e-3)
    for change, text in ((dict(irad_co2=1), "co2 tracer"), (dict(irad_o3=1), "o3 tracer"), (dict(irad_o3=4), "o3_vmr"),
                         (dict(irad_ch4=3), "ghg_vmr"), (dict(irad_n2o=13), "ghg_vmr"), (dict(irad_h2o=2), "irad_h2o"),
                         (dict(irad_o2=3), "irad_o2")):
        with pytest.raises(ValueError, match=text):
            host.gas_profiles(CFG._replace(**change), p_full, q)
    with pytest.raises(ValueError, match="minimum size"):
        host.prepare_cloud_particle_size_for_optics(CFG, (5.0, 4.0, 10.0, 180.0), q, q, q, q, q, None, None)
    with pytest.raises(ValueError, match="bands 9 to 11"):
        host.set_fractions(np.array([[1.0, 2.0], [2.0, 3.0]]))
    with pytest.raises(ValueError, match="not contiguous"):
        host.surface_flux_partition(np.zeros((2, 12)), np.array([[1, 3], [1, 4]]), q, q, q)


def test_solar_source_carries_the_band_irradiance():
    lims = np.stack([np.arange(12.0), np.arange(12.0) + 1.0]) * 3000.0
    spec = host.IconAesSpectral(
        sw_band_lims_wvn=lims, sw_band2gpt=np.stack([2 * np.arange(12) + 1, 2 * np.arange(12) + 2]),
        sw_solar_source=np.arange(1.0, 25.0), nbndlw=3, press_min=1.0, press_max=1.1e5, temp_min=100.0, temp_max=355.0,
        lw_radius_limits=(2.5, 21.5, 10.0, 180.0), sw_radius_limits=(2.5, 21.5, 10.0, 180.0))
    ssi = jnp.asarray(np.linspace(5.0, 340.0, 12))
    toa = host.solar_source(CFG, spec, ssi, jnp.asarray([0.5, 0.0, -0.2]))
    np.testing.assert_allclose(toa[0].reshape(12, 2).sum(axis=1), ssi, rtol=1e-14)
    assert not np.any(toa[1:])
    with pytest.raises(ValueError, match="12 shortwave bands"):
        host.solar_source(CFG, spec, jnp.ones(14), jnp.asarray([0.5]))
