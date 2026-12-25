"""ICON 2026.10 stochastic deep convection (``mo_stoch_deep``), its MINSTD generator and its Poisson draw against the
compiled-ICON fixtures.

Hard form (stage B of the port): bitwise on every banked case under glibc's exp / log and fixed XLA flags, and the
one-operation changes that show the comparison can fail.  Fixtures and rules:
``.physics-validator/icon_oracle/nwp_stoch_deep_sde`` (RULES.md).
"""
import math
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
HARD = sd.IconStochDeepConfig(**sd.ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT)       # ICON's switches and whole counts
UNIT = HARD._replace(mean_cloud_mass_flux=1.0, mean_cloud_lifetime_s=1.0)
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _compare(*args, flags=XLA):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=flags)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), *args], env=env, capture_output=True, text=True)


def test_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    # 12 deep cases twice (one without a deep cell), 20 generator cases x 3, 3 Poisson cases
    assert "35 cases, 179 arrays compared, 179 BITWISE, 0 differ, 0 wrong" in r.stdout, r.stdout[-2000:]
    assert "9 cells outside the range" in r.stdout and "two diagnostics of 26 cells with a subnormal flux" in r.stdout


# changed operation -> arrays compared, arrays that stop being bitwise, one of them
MUTANTS = {
    "seed_order": (60, 24, "rng_1d_full20261224/u"),
    "scale_division": (60, 11, "rng_1d_seed1/u"),
    "table_order": (3, 2, "poisson_ties/count"),
    "tie": (3, 2, "poisson_ties/count"),
    "one_cloud_double": (10, 6, "deep_literal/pclmf"),
    "flux_order": (10, 6, "deep_mixed/pclmf"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_one_changed_operation_is_seen(name):
    r = _compare("--mutant", name)
    n, bad, tag = MUTANTS[name]
    assert r.returncode == 4, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{n} arrays compared, {n - bad} BITWISE, {bad} differ, 0 wrong" in r.stdout, r.stdout[-2000:]
    assert f"{tag}: DIFF" in r.stdout


def test_generator_and_poisson_draw_as_shipped():
    """ICON's random numbers and counts, bit for bit, with XLA's default flags and XLA's own exp / log."""
    r = _compare("--no-libm", "--only", "rng_,poisson_", flags="")
    assert r.returncode == 0 and "63 arrays compared, 63 BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def test_undefined_poisson_mean_gives_nan_and_ends():
    """Guard G1: ICON's table size is undefined there; the port must neither hang nor return a count."""
    bad = jnp.array([jnp.nan, jnp.inf, -jnp.inf, -0.951, -1.0, 1.08e8])
    assert jnp.isnan(sd.icon_poisson(bad, 0.5)).all()
    assert sd.icon_poisson(-0.95, 0.5) == 0.0
    out = sd.icon_deep_stoch_sde(jnp.array([jnp.nan, 0.01]), 1, 1e10, 1e-9, 0.01, jnp.full((2, 700), 0.5), 600.0, HARD)
    assert jnp.isnan(out.cloud_number[0]) and jnp.isnan(out.mass_flux[0]) and jnp.isfinite(out.mass_flux[1])


def test_shorter_uniform_array_caps_the_clouds_at_its_length():
    """The cap of ICON (5120 numbers, :207-219) follows the length K of ``u``; below it the result does not depend on K."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([5, 6])))[1]
    args = (jnp.array([0.02, 0.05]), 1, 1.0e11, 1.0e-9, 0.02)
    full, cut = (sd.icon_deep_stoch_sde(*args, x, 600.0, HARD) for x in (u, u[:, :700]))
    assert 0.0 < float((full.births + full.deaths).max()) < 600.0
    np.testing.assert_array_equal(full.mass_flux, cut.mass_flux)
    # about (1111, 2222) and (667, 222) clouds drawn, 600 allowed
    many = sd.icon_deep_stoch_sde(jnp.array([0.1, 0.06]), 1, 1.0e12, jnp.array([1.0e-8, 1.0e-9]), 0.2, u[:, :700], 600.0, HARD)
    for c in range(2):
        drawn = [int(sd.icon_poisson(m[c], u[c, k])) for m, k in ((many.birth_mean, 0), (many.death_mean, 49))]
        excess = (sum(drawn) + 100) / 700 - 1.0
        assert excess > 0.0
        assert [int(many.births[c]), int(many.deaths[c])] == [n - math.ceil((n + 50) * excess) for n in drawn]


@pytest.mark.parametrize("n_u", [626, 5120])
def test_every_capped_birth_has_a_number(n_u, monkeypatch):
    """Without deaths the cap leaves the most births.  They must all find a number in ``u``, down to the shortest one allowed:
    numbers of births from 0 to 3 K are put in place of the Poisson draw, each cloud brings a flux of log 2."""
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width: mean)
    n = jnp.arange(0.0, 3 * n_u, 1 if n_u < 1000 else 20).at[-1].set(n_u - 75.0)      # the maximum is at K - 75
    out = sd.icon_deep_stoch_sde(n, 1, 1.0, 0.0, 1.0, jnp.full((n.size, n_u), 0.5), 1.0, UNIT)
    np.testing.assert_array_equal(jnp.round(out.mass_flux_born / jnp.log(2.0)), jnp.maximum(out.births, 0.0))
    assert float(out.births.max()) == n_u - 100.0


@pytest.mark.parametrize("n_u, pairs", [
    (5120, [(50, 5994), (2510, 2860), (5070, 2083)]),
    (700, [((t * 7919) % (t - 100), t - 100 - (t * 7919) % (t - 100)) for t in range(701, 1401)])])
def test_cap_keeps_icons_division_under_any_flags(n_u, pairs, monkeypatch):
    """The flags of this process, under jit: XLA must not replace total/K by total*(1/K), whose rounding the ceiling turns into
    a whole cloud (without the barrier 3 of the 3 and 11 of the 700 pairs change; job 11942755)."""
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width: mean)
    births, deaths = np.array(pairs, float).T
    out = jax.jit(lambda b, d, u: sd.icon_deep_stoch_sde(b, 1, 1.0, d, 1.0, u, 1.0, UNIT))(
        births, deaths, jnp.full((births.size, n_u), 0.5))
    want = [[n - math.ceil((n + 50) * ((b + d + 100) / n_u - 1.0)) for n in (b, d)] for b, d in pairs]
    np.testing.assert_array_equal(np.stack([out.births, out.deaths], axis=1), want)


def test_cap_beyond_4_byte_integers_gives_nan(monkeypatch):
    """Guard G5: each CEILING (:215-216) and the sum of the capped counts (:217) are 4-byte integers.  2**31 = 2.1475e9."""
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width: mean)
    pairs = np.array([(3.2e6, 0.0), (1.6e6, 1.6e6), (0.0, 3.2e6),      # reductions 1.997e9; 9.99e8 twice: ICON defined
                      (3.319e6, 0.0), (0.0, 3.319e6),                  # reduction 2.1483e9, sum of the counts -2.1450e9
                      (2.0e6, 2.0e6),                                  # reductions 1.56e9 each, sum -3.12e9
                      (3.4e6, 0.0), (0.0, 3.4e6)])                     # both
    out = sd.icon_deep_stoch_sde(pairs[:, 0], 1, 1.0, pairs[:, 1], 1.0, jnp.full((8, 5120), 0.5), 1.0, UNIT)
    for x in (out.births, out.deaths, out.cloud_number, out.cloud_mass_flux, out.mass_flux):
        assert np.isfinite(x[:3]).all() and np.isnan(x[3:]).all()


def test_cloud_number_change_is_single_precision():
    """ICON's FLOAT (:249, :273-274) rounds counts beyond 2**24.  Values of ICON's compiled routine for one cell of 1 m2 with
    seed 1001 and 333701 expected deaths (job 11942499, RULES.md).  The drawn counts
    are -3206 and -21034395 after the cap; their exact difference 21031189 would give 22532843.5."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([1001])))[1]
    out = sd.icon_deep_stoch_sde(0.0, 1, 1.0, 1501654.5, 33036399000000.004, u, 600.0, HARD)
    assert (int(out.births[0]), int(out.deaths[0]), float(out.cloud_number[0])) == (-3206, -21034396, 22532842.5)


def test_state_type_and_float32_parameters():
    """Computed in float64 whatever the types of the parameters, returned in the type of the state, float64 for integers."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([7])))[1]

    def run(number, flux, area=1.0e10, **kw):
        out = sd.icon_deep_stoch_sde(0.02, 1, area, number, flux, u, 600.0, HARD._replace(**kw))
        assert all(np.isfinite(x).all() for x in out)
        return out

    ref = run(1.0e-9, 0.02)
    assert float(ref.birth_mean[0]) == 0.02 * 1.0e10 / 5.4e10 * 600.0 != 0.02 * 1.0e10 / float(np.float32(5.4e10)) * 600.0
    single = run(1.0e-9, 0.02, mean_cloud_mass_flux=jnp.float32(2.0e7), mean_cloud_lifetime_s=jnp.float32(2700.0))
    assert all(np.array_equal(a, b) for a, b in zip(single, ref))
    state = np.float32(1.0e-9), np.float32(0.02)
    for x, y in zip(run(*state), run(*map(float, state))):
        assert x.dtype == jnp.float32 and np.array_equal(x, y.astype(jnp.float32))
    whole, floats = run(3, 1, area=1.0), run(3.0, 1.0, area=1.0)              # 0.67 expected deaths
    assert all(x.dtype == jnp.float64 and np.array_equal(x, y) for x, y in zip(whole, floats))
    state = sd.icon_minstd_uniform(jnp.array([100000.0], jnp.float32))[0]
    assert float(state[0]) == 100000 * 48271 % (2 ** 31 - 1)


def test_refusals():
    for n_u in (625, 5121):
        with pytest.raises(ValueError, match="u needs 626 to 5120 numbers"):
            sd.icon_deep_stoch_sde(0.01, 1, 1e10, 0.0, 0.0, jnp.zeros(n_u), 600.0)
    with pytest.raises(ValueError, match="u needs 626 to 5120 numbers per cell, got 0"):
        sd.icon_deep_stoch_sde(0.01, 1, 1e10, 0.0, 0.0, 0.5, 600.0)
    with pytest.raises(ValueError, match="n_streams must be in 1..5120"):
        sd.icon_minstd_state(1, 5121)
    with jax.enable_x64(False):
        for call in (lambda: sd.icon_minstd_state(1), lambda: sd.icon_minstd_uniform(jnp.ones(3)),
                     lambda: sd.icon_minstd_uniform_2d(jnp.ones(3), 3, 2), lambda: sd.icon_poisson(1.0, 0.5),
                     lambda: sd.icon_deep_stoch_sde(0.01, 1, 1e10, 0.0, 0.0, jnp.zeros(700), 600.0)):
            with pytest.raises(ValueError, match="jax_enable_x64"):
                call()
