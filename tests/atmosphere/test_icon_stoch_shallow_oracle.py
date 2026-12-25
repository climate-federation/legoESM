"""ICON 2026.10 stochastic shallow convection (``mo_stoch_sde``: ``shallow_stoch_sde``) against the compiled-ICON fixtures.

Hard form (stage B of the port): bitwise on every banked case under glibc's exp / log / pow / tgamma and fixed XLA flags, the
one-operation changes that show the comparison can fail, and what the bank does not hold: the cap for given counts, counts beyond
2**24, ICON's guards.  Fixtures and rules: ``.physics-validator/icon_oracle/nwp_stoch_shallow_sde`` (RULES.md).  All comparisons
are exact.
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
from legoesm.atmosphere.physics.convection import icon_stoch_shallow as ss

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_shallow_sde"
BANK = PV / "banked" / "fixtures"
HARD = ss.IconStochShallowConfig(**ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT)       # ICON's switches and whole counts
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), *args], env=env, capture_output=True, text=True)


def test_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    # 19 scheme cases twice (banked and own random numbers) x 7 arrays, 1 case for GAMMA
    # with a subnormal input: 36 cells of edges, 34 of fluxes
    assert ("20 cases, 267 arrays compared, 267 BITWISE, 0 differ, 0 wrong; 9 cells outside the range not compared, 70 cells with a subnormal "
            "input compared with ICON's result for a zero in its place, 24 cloud fluxes passed through as subnormal numbers\n") in r.stdout, r.stdout[-2000:]


# changed operation -> arrays that stop being bitwise (of 14), one of them
MUTANTS = {
    "one_cloud_double": (8, "shallow_literal/pclmf_a"),
    "zero_flux_upward": (14, "shallow_fluxes/mfp"),
    "birth_order": (2, "shallow_mixed/x3d"),
    "spinup_index": (14, "shallow_spinup/pclnum_p"),
    "cap_births_elsewhere": (8, "shallow_cap/pclmf_a"),
    "flux_order": (6, "shallow_mixed/pclmf_a"),
    "no_deaths_sign": (6, "shallow_edges/pclnum_a"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_one_changed_operation_is_seen(name):
    r = _compare("--mutant", name)
    bad, tag = MUTANTS[name]
    assert r.returncode == 4, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"14 arrays compared, {14 - bad} BITWISE, {bad} differ, 0 wrong" in r.stdout, r.stdout[-2000:]
    assert f"{tag}: DIFF" in r.stdout


def _run(n, **over):
    """``n`` equal shallow cells of 10 km with a few clouds, u = 0.5."""
    kw = dict(mass_flux_bulk=0.05, ktype=2, cell_area=1.0e8, sensible_heat_flux=-20.0, latent_heat_flux=-150.0, temperature=295.0,
              geopotential_base=9.0e3, mse_excess=1.0e4, cloud_number=jnp.full((2, n), 2.0e-7), cloud_mass_flux=jnp.full((2, n), 0.01),
              u=jnp.full((n, sd.N_STREAMS), 0.5), dt=300.0, config=HARD) | over
    return ss.icon_shallow_stoch_sde(**kw)


def _with_counts(monkeypatch, counts, n_u=sd.N_STREAMS, ktype=2, first=None, **over):
    """The scheme with the Poisson draw replaced by ``counts``: (cells, 4) active born, active dying, passive born, passive dying.
    Weibull shape 1 and u = 0.5: a new cloud brings (log 2) * scale * 1/area."""
    c = np.array(counts, float)
    draws = iter([c[:, ::2].T, c[:, 1::2].T] + ([] if first is None else [np.array(first, float).T]))
    monkeypatch.setattr(ss, "icon_poisson", lambda mean, u, width: jnp.asarray(next(draws)))
    n = len(c)
    return jax.jit(lambda u: _run(n, u=u, ktype=ktype, config=HARD._replace(weibull_shape=1.0), **over))(jnp.full((n, n_u), 0.5))


def _icon_cap(counts, n_u, idx=200, share=0.25, ratio=lambda total, n_u: total / n_u):
    """:403-412 (share 0.25) and :529-534 (0.5) in Python."""
    e = ratio(sum(counts) + idx, n_u) - 1.0
    return [n - math.ceil((n + idx * share) * e) if e > 0 else n for n in counts]


def _depend_on_counts(out):
    return (out.births, out.deaths, out.mass_flux_born, out.mass_flux_died, out.cloud_number, out.cloud_mass_flux, out.mass_flux, out.cell_clouds)


def _counts(out):
    return np.stack([out.births[0], out.deaths[0], out.births[1], out.deaths[1]], axis=1)


@pytest.mark.parametrize("n_u, drawn", [
    (5120, [[6837, 309, 1238, 120], [4268, 751, 415, 2830], [2414, 1629, 270, 1695], [495, 6592, 2510, 361], [10, 20, 30, 40]]),
    (1000, [[450, 111, 188, 457], [27, 1070, 38, 65], [200, 398, 482, 348], [1070, 216, 163, 126], [200, 200, 200, 200]])])
def test_cap_keeps_icons_division_under_any_flags(n_u, drawn, monkeypatch):
    """The flags of this process, under jit.  In all but the last cell total*(1/K) in place of total/K changes a count."""
    out = _with_counts(monkeypatch, drawn, n_u)
    np.testing.assert_array_equal(_counts(out), [_icon_cap(d, n_u) for d in drawn])
    changed = [_icon_cap(d, n_u, ratio=lambda total, n_u: total * (1.0 / n_u)) != _icon_cap(d, n_u) for d in drawn]
    assert changed == [True] * (len(drawn) - 1) + [False]


def test_cap_of_a_spin_up_and_of_cells_that_are_not_shallow(monkeypatch):
    drawn = [[3000, 0, 2500, 0], [4919, 0, 0, 0], [4920, 0, 0, 0]]
    empty = dict(cloud_number=jnp.zeros((2, 3)), cloud_mass_flux=jnp.zeros((2, 3)))
    out = _with_counts(monkeypatch, drawn, first=[[7, 9]] * 3, spinup=True, **empty)
    np.testing.assert_array_equal(_counts(out), [_icon_cap(d, 5120, idx=201) for d in drawn])
    assert _icon_cap(drawn[1], 5120, idx=201) == drawn[1] != _icon_cap(drawn[2], 5120, idx=201)      # 201 numbers are gone, not 200
    np.testing.assert_array_equal(out.cloud_number[1, 1:], np.array([9 + 0, 9 - 1 + 1]) * 1.0e-8)
    drawn = [[0, 3000, 0, 2500], [0, 0, 0, 6000]]
    out = _with_counts(monkeypatch, drawn, ktype=0)
    np.testing.assert_array_equal(_counts(out)[:, 1::2], [_icon_cap(d, 5120, share=0.5)[1::2] for d in drawn])
    assert not out.births.any()


@pytest.mark.parametrize("n_u", [201, 1000, 5120])
def test_every_cloud_has_a_number(n_u, monkeypatch):
    """Guard G5: with 4973 to 5017 active births alone ICON reads rn_u(5121).  The port counts as many clouds as find a number.
    Births of one kind alone, 0 to 3 K of them; each new cloud brings the same flux."""
    n = np.arange(0, 3 * n_u, max(1, n_u // 1000))
    for kind, mean_flux in enumerate((3.0e-5 * 51200.0 ** 2, 5.0e4)):
        drawn = np.zeros((n.size, 4))
        drawn[:, 2 * kind] = n
        out = _with_counts(monkeypatch, drawn, n_u, sensible_heat_flux=0.0)
        one = math.log(2.0) * mean_flux * 1.0e-8
        np.testing.assert_array_equal(jnp.round(out.mass_flux_born[kind] / one), jnp.maximum(out.births[kind], 0.0))
        if kind == 0:
            icon = np.array([_icon_cap(d, n_u)[0] for d in drawn.tolist()])
            np.testing.assert_array_equal(out.births[0], np.minimum(icon, n_u - 200))
            if n_u == 5120:
                assert n[icon > n_u - 200].tolist() == [x for x in n if 4973 <= x <= 5017]


def test_cap_beyond_4_byte_integers_gives_nan(monkeypatch):
    """Guard G6: each CEILING (:407-410) and the sum of the capped counts (:411) are 4-byte integers.  2**31 = 2.1475e9."""
    drawn = [[3.2e6, 0, 0, 0], [8.0e5] * 4, [8.3e5] * 4,                # reductions 1.997e9; 4 x 4.99e8; 4 x 5.374e8, sum -2.1464e9
             [3.319e6, 0, 0, 0], [0, 0, 0, 3.319e6],                    # one reduction of 2.1484e9
             [1.0e6] * 4]                                               # reductions 7.8e8 each, sum -3.12e9
    out = _with_counts(monkeypatch, drawn)
    np.testing.assert_array_equal(_counts(out)[:3], [np.float32(_icon_cap(d, 5120)) for d in drawn[:3]])
    for x in _depend_on_counts(out):
        assert np.isfinite(x[..., :3]).all() and np.isnan(x[..., 3:]).all()


def test_counts_beyond_2_to_24_are_single_precision():
    """ICON's FLOAT (:383-384, :463-467, :569-571) rounds there.  Numbers of ICON's compiled routine (job 11943151, RULES.md)."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([1004, 11])))[1]
    act = 3.0e-5 * 51200.0 ** 2
    # not shallow, 511801 deaths expected; after the cap their number is -50304586, ICON continues with -50304584
    decay = _run(1, u=u[:1], ktype=0, cell_area=1.0, cloud_number=jnp.array([[2197313.0], [0.0]]),
                 cloud_mass_flux=jnp.array([[2197313.0 * act], [0.0]]))
    assert [float(x) for x in (decay.deaths[0, 0], decay.cloud_number[0, 0], decay.cloud_number[1, 0])] == [-50304584.0, 52501897.0, 9914.0]
    # spin-up: 17501405 active and 18336985 passive clouds drawn, both odd; 26 and 55 born in the step
    start = _run(1, u=u[1:], cell_area=1.0e12, mass_flux_bulk=1.75e7 * act / 0.6 / 1.0e12, sensible_heat_flux=10.0, dt=0.01, spinup=True,
                 cloud_number=jnp.zeros((2, 1)), cloud_mass_flux=jnp.zeros((2, 1)))
    assert start.births[:, 0].tolist() == [26.0, 55.0]
    assert np.round(np.asarray(start.cloud_number[:, 0]) * 1.0e12).tolist() == [17501404.0 + 26, 18336984.0 + 55]


def test_shorter_uniform_array():
    """The result does not depend on the length K of ``u`` as long as the clouds of a cell find a number."""
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.array([5, 6, 7])))[1]
    kw = dict(cell_area=1.0e9, cloud_mass_flux=jnp.full((2, 3), 0.02))
    full, cut = (_run(3, u=x, **kw) for x in (u, u[:, :330]))
    used = 200 + _counts(full).sum(1)
    assert 250 < used.min() and used.max() < 330
    assert all(np.array_equal(a, b) for a, b in zip(full, cut))


@pytest.mark.parametrize("config", [HARD, ss.IconStochShallowConfig()], ids=["hard", "default"])
@pytest.mark.parametrize("unused", [0.0, jnp.nan])
def test_cells_without_convection(unused, config):
    """There ICON passes dh = 0, no bulk flux and no cloud base (mo_cumaster.f90:700); all but type, area and state may also be undefined:
    no NaN, not in the derivatives either."""
    n = 5                                                               # shallow, shallow with downward flux, off, off and empty, mid-level
    u = sd.icon_minstd_uniform(sd.icon_minstd_state(jnp.arange(1, n + 1)))[1]
    alive = jnp.array([1.0, 1.0, 1.0, 0.0, 1.0])
    x = dict(mass_flux_bulk=jnp.array([0.05, 0.05, 0.0, 0.0, 0.05]), sensible_heat_flux=jnp.array([-20.0, 20.0, 0.0, -20.0, -20.0]),
             latent_heat_flux=jnp.array([-150.0, -150.0, 0.0, 0.0, -150.0]), temperature=jnp.full(n, 290.0),
             geopotential_base=jnp.array([9.0e3, 9.0e3, 0.0, 0.0, 9.0e3]), mse_excess=jnp.array([1.0e4, 1.0e4, 0.0, 0.0, 0.0]),
             cloud_number=2.0e-7 * jnp.stack([alive, alive]), cloud_mass_flux=0.01 * jnp.stack([alive, alive]), cell_area=jnp.full(n, 1.0e8))
    if unused != 0.0:
        for k in ("mass_flux_bulk", "sensible_heat_flux", "latent_heat_flux", "temperature", "geopotential_base", "mse_excess"):
            x[k] = x[k].at[2:].set(unused)

    def total(x):
        out = _run(n, u=u, ktype=jnp.array([2, 2, 0, 0, 3]), config=config, **x)
        return sum(v.sum() for v in out), out
    grad, out = jax.grad(total, has_aux=True)(x)
    assert all(np.isfinite(v).all() for v in (*out, *grad.values()))
    assert (np.asarray(out.births).sum(0) > 0).tolist() == [True, True, False, False, False]
    assert float(grad["mse_excess"][0]) != 0.0 and not grad["mse_excess"][1:].any()


def test_death_rate_floor():
    """``MAX(..., 1.E-10)`` of :228 binds only for time steps below 1e-10 s, which no fixture has."""
    number = jnp.full((2, 1), 5.0)
    out = _run(1, cell_area=1.0, cloud_number=number, cloud_mass_flux=jnp.full((2, 1), 1.0e-30), dt=1.0e-11)
    np.testing.assert_array_equal(out.death_mean, 5.0 / 1.0e-10 * 1.0e-11)


def test_undefined_poisson_mean_gives_nan():
    """Guard G1, for all outputs of the cell that the counts enter, also if only one of the four means is undefined."""
    passive = jnp.array([[2.0e-7] * 3, [2.0e-7, 1.0e4, 2.0e-7]])                     # 1e12 passive clouds
    out = _run(3, mass_flux_bulk=jnp.array([jnp.nan, 0.05, 0.05]), cloud_number=passive)
    assert out.death_mean[1, 1] > 1.08e8 and jnp.isfinite(out.birth_mean[:, 1]).all() and out.death_mean[0, 1] < 100.0
    for x in _depend_on_counts(out):
        assert jnp.isnan(x[..., :2]).all() and jnp.isfinite(x[..., 2]).all()
    # a spin-up: 1.12e8 passive clouds expected in the first cell, 1.12e5 in the second; dt = 0, so no births
    out = _run(2, mass_flux_bulk=jnp.array([1.4e5, 1.4e2]), mse_excess=1.0, dt=0.0, spinup=True, cloud_number=jnp.zeros((2, 2)),
               cloud_mass_flux=jnp.zeros((2, 2)))
    assert not out.birth_mean.any() and 0.0 < out.cloud_number[0, 1] * 1.0e8 < 1.0e5 < out.cloud_number[1, 1] * 1.0e8
    for x in _depend_on_counts(out):
        assert jnp.isnan(x[..., 0]).all() and jnp.isfinite(x[..., 1]).all()


def test_state_type_and_float32_parameters():
    """Computed in float64 whatever the types of the parameters, returned in the type of the state, float64 for integers."""
    ref = _run(2)
    exact = ss.IconStochShallowConfig(0.5, 0.25, 0.5, 2.0 ** -15, 0.125, 0.5, 5.0e4, **ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT)
    config = exact._replace(**{k: jnp.float32(x) for k, x in exact._asdict().items() if k not in ss.STOCH_SHALLOW_WIDTH_FIELDS})
    a, b = (_run(2, config=c, dt=d) for c, d in ((config, jnp.float32(300.0)), (exact, 300.0)))
    assert all(np.array_equal(x, y) and x.dtype == jnp.float64 for x, y in zip(a, b)) and not np.array_equal(a.mass_flux, ref.mass_flux)
    single = _run(2, cloud_number=jnp.full((2, 2), 2.0e-7, jnp.float32), cloud_mass_flux=jnp.full((2, 2), 0.01, jnp.float32))
    assert all(x.dtype == jnp.float32 and np.isfinite(x).all() for x in single)
    whole, floats = (_run(2, cell_area=1.0, cloud_number=jnp.full((2, 2), 3, t), cloud_mass_flux=jnp.full((2, 2), 200000, t))
                     for t in (jnp.int32, jnp.float64))
    assert all(x.dtype == jnp.float64 and np.array_equal(x, y) for x, y in zip(whole, floats))


def test_refusals():
    for n_u in (200, 5121):
        with pytest.raises(ValueError, match="u needs 201 to 5120 numbers"):
            _run(1, u=jnp.zeros((1, n_u)))
    with pytest.raises(ValueError, match="u needs 201 to 5120 numbers per cell, got 0"):
        _run(1, u=0.5)
    for bad in (1.0e-7, jnp.zeros(2), jnp.zeros((2, 1)), jnp.zeros((3, 2))):          # 2 cells: [n1, n2] is not a state
        for name in ("cloud_number", "cloud_mass_flux"):
            with pytest.raises(ValueError, match=name + " needs the shape"):
                _run(2, **{name: bad})
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            _run(1)
