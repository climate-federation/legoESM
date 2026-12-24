"""ICON 2026.10 stochastic deep convection (``mo_stoch_deep``), its MINSTD generator and its Poisson draw against the
compiled-ICON fixtures.

Hard form (stage B of the port): bitwise on every banked case under glibc's exp / log and fixed XLA flags, and the
one-operation changes that show the comparison can fail.  Fixtures and rules:
``.physics-validator/icon_oracle/nwp_stoch_deep_sde`` (RULES.md).
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_deep_sde"
BANK = PV / "banked" / "fixtures"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _compare(*args, flags=XLA):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=flags)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), *args], env=env, capture_output=True, text=True)


def test_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    # 12 deep cases twice (one without a deep cell), 20 generator cases x 3, 3 Poisson cases
    assert "35 cases, 179 arrays compared, 179 BITWISE, 0 differ, 0 wrong" in r.stdout, r.stdout[-2000:]
    assert "9 cells outside the range" in r.stdout and "26 cells with a subnormal flux" in r.stdout


# changed operation -> arrays compared, arrays that stop being bitwise, one of them
MUTANTS = {
    "seed_order": (60, 24, "rng_1d_full20261224/u"),
    "scale_division": (60, 11, "rng_1d_seed7/u"),
    "table_order": (3, 2, "poisson_ties/count"),
    "tie": (3, 2, "poisson_ties/count"),
    "one_cloud_double": (116, 6, "deep_literal/pclmf"),
    "flux_order": (116, 38, "deep_evolve/pclmf"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_one_changed_operation_is_seen(name):
    r = _compare("--mutant", name)
    n, bad, tag = MUTANTS[name]
    assert r.returncode == 4, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{n} arrays compared, {n - bad} BITWISE, {bad} differ, 0 wrong" in r.stdout, r.stdout[-2000:]
    assert f"{tag}: DIFF" in r.stdout


def test_generator_and_poisson_draw_as_shipped():
    """ICON's random numbers bit for bit, and its counts, with XLA's default flags and XLA's own exp / log."""
    r = _compare("--no-libm", "--only", "rng_", flags="")
    assert r.returncode == 0 and "60 arrays compared, 60 BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]
    z = np.load(BANK / "poisson_sweep.npz")
    np.testing.assert_array_equal(sd.icon_poisson(z["in_mu"], z["in_u"]), z["out_count"])


def test_undefined_poisson_mean_gives_nan_and_ends():
    """Guard G1: ICON's table size is undefined there; the port must neither hang nor return a count."""
    bad = jnp.array([jnp.nan, jnp.inf, -jnp.inf, -0.951, -1.0, 1.08e8])
    assert jnp.isnan(sd.icon_poisson(bad, 0.5)).all()
    assert sd.icon_poisson(-0.95, 0.5) == 0.0
    out = sd.icon_deep_stoch_sde(jnp.array([jnp.nan, 0.01]), 1, 1e10, 1e-9, 0.01, jnp.full((2, 200), 0.5), 600.0)
    assert jnp.isnan(out.cloud_number[0]) and jnp.isnan(out.mass_flux[0]) and jnp.isfinite(out.mass_flux[1])


def test_shorter_uniform_array_caps_the_clouds_at_its_length():
    """The cap of ICON (5120 numbers) follows the length of ``u``; below it the result does not depend on the length."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([5, 6])))[1]
    args = (jnp.array([0.02, 0.05]), 1, 1.0e11, 1.0e-9, 0.02)
    full, cut = (sd.icon_deep_stoch_sde(*args, x, 600.0) for x in (u, u[:, :300]))
    assert float((full.births + full.deaths).max()) < 200.0
    np.testing.assert_array_equal(full.mass_flux, cut.mass_flux)
    many = sd.icon_deep_stoch_sde(1.0, 1, 1.0e11, 1.0e-8, 0.2, u[:1, :300], 600.0)
    assert float(many.births[0] + many.deaths[0]) <= 200.0


def test_refusals(monkeypatch):
    with pytest.raises(ValueError, match="more than 100 numbers"):
        sd.icon_deep_stoch_sde(0.01, 1, 1e10, 0.0, 0.0, jnp.zeros(100), 600.0)
    with pytest.raises(ValueError, match="n_streams must be in 1..5120"):
        sd.icon_minstd_state(1, 5121)
    monkeypatch.setattr(sd.jax.config, "read", lambda name: False)
    for call in (lambda: sd.icon_minstd_state(1), lambda: sd.icon_poisson(1.0, 0.5),
                 lambda: sd.icon_deep_stoch_sde(0.01, 1, 1e10, 0.0, 0.0, jnp.zeros(200), 600.0)):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            call()
