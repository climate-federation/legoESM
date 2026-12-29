"""ICON AES prescribed droplet number: the port against the compiled ICON routine.

* HARD LIMIT (both widths 0): bitwise with ICON on every banked fixture, in a subprocess with
  the oracle XLA flags and glibc's ``exp``; seven one-site mutants of the port are noticed.
* GAP: each width at its default (the other 0) against the hard form, per fixture column,
  stored in ``icon_aes_droplet_number_smooth_gaps.json`` (``port/smooth_gaps.py --write``).
* GRADIENT: ``check_grads`` inside each smoothing band at the default, finite at 12 pressures
  including 0 and both switch points, no jump of value or slope across a band.
"""
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.test_util import check_grads

from legoesm.atmosphere.physics.clouds import icon_aes_droplet_number as adn

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "aes_phy_diag_helpers"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
GAPS = json.loads(Path(__file__).with_name("icon_aes_droplet_number_smooth_gaps.json").read_text())
FIELDS = ("limiter_rel_width", "comparison_rel_width")
DEFAULT = adn.IconAesDropletNumberConfig()
# cn1lnd = 0: the capped exponential is then the whole land output (fixture dn_edges)
EDGES = DEFAULT._replace(cn1lnd=0.0, cn2lnd=220.25, cn1sea=15.02, cn2sea=60.07)


@pytest.fixture(autouse=True)
def _x64():
    """Per test, not at import: tests/conftest.py restores the flag after each test."""
    jax.config.update("jax_enable_x64", True)


def _column(p, land, cfg):
    """One land or sea column at pressures ``p``."""
    return adn.icon_aes_droplet_number(p[None, :], jnp.array([float(land)]), jnp.zeros(1), cfg)[0]


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_hard_limit_is_bitwise_icon():
    r = _compare()
    assert r.returncode == 0, r.stdout + r.stderr[-4000:]
    assert "RESULT port-vs-oracle (hard): 4 fixtures, ALL BITWISE" in r.stdout


def test_one_site_mutants_are_noticed():
    """Which fixtures notice each mutant; dn_edges is the finite case that sees the cap and ``<``."""
    r = _compare("--mutants")
    assert r.returncode == 0, r.stdout + r.stderr[-4000:]
    seen = {}
    for line in r.stdout.splitlines():
        if line.startswith("RESULT mutant "):
            name, bad = line[len("RESULT mutant "):].split(": noticed by ")
            seen[name.strip("'\"")] = {c for c in ("dn_default", "dn_alt", "dn_edges", "dn_nonfinite") if c in bad}
    every = {"dn_default", "dn_alt", "dn_edges", "dn_nonfinite"}
    assert seen == {
        "cap removed": {"dn_edges", "dn_nonfinite"},
        "cap on the square": {"dn_nonfinite"},
        "<= for <": {"dn_edges", "dn_nonfinite"},
        "glacier test dropped": every,
        "cn1sea read as cn1lnd": every - {"dn_default"},
        "land and sea swapped": every,
        "flushing mask test": every - {"dn_nonfinite"},
    }


def test_defaults_are_icon_s_and_unknown_width_raises():
    z = np.load(PV / "banked" / "dn_default.npz")
    assert DEFAULT[:4] == tuple(z["set_default_cn"])          # returned by ICON's init_aes_cop_config
    assert (DEFAULT.limiter_rel_width, DEFAULT.comparison_rel_width) == (0.01, 0.01)
    assert adn.ICON_AES_DROPLET_NUMBER_HARD_LIMIT == dict.fromkeys(FIELDS, 0.0)
    # a call without a config is the smooth default
    assert inspect.signature(adn.icon_aes_droplet_number).parameters["config"].default == DEFAULT
    for k in FIELDS:
        with pytest.raises(ValueError, match=k):
            _column(jnp.array([5e4]), True, DEFAULT._replace(**{k: -0.01}))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_profile_and_masks(dtype):
    """cn2 at p >= 800 hPa, cn1 at p <= 100 hPa; a glacier cell takes the sea numbers."""
    p = jnp.array([[1000.0, 5000.0, 80000.0, 101325.0]] * 4, dtype)
    land, glacier = jnp.array([1.0, 0.3, 0.0, 1.0], dtype), jnp.array([0.0, 0.0, 0.0, 0.2], dtype)
    n = adn.icon_aes_droplet_number(p, land, glacier)
    assert n.dtype == dtype and n.shape == p.shape
    sea, lnd = [20e6, 20e6, 80e6, 80e6], [20e6, 20e6, 180e6, 180e6]
    np.testing.assert_allclose(n, [lnd, lnd, sea, sea], rtol=1e-6)


def test_positive_is_ieee_for_every_class_of_number():
    for dtype in (np.float32, np.float64):
        tiny = np.nextafter(dtype(0), dtype(1))
        x = np.array([tiny, -tiny, 0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, -np.nan], dtype)
        for f in (adn._positive, jax.jit(adn._positive)):
            np.testing.assert_array_equal(np.asarray(f(x)), x > 0)


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.bool_])
def test_integer_and_boolean_inputs_are_promoted(dtype):
    """A 0/1 or 0/255 mask selects the land numbers, an integer pressure keeps the fractions of cn*."""
    p, zero = np.array([[80000]], np.int32), np.zeros(1, dtype)
    top = np.array([1 if dtype == np.bool_ else np.iinfo(np.uint8).max], dtype)
    np.testing.assert_allclose(adn.icon_aes_droplet_number(p, top, zero, EDGES), [[220.25e6]], rtol=1e-6)
    np.testing.assert_allclose(adn.icon_aes_droplet_number(p, zero, zero, EDGES), [[60.07e6]], rtol=1e-6)


@pytest.mark.parametrize("case", ["dn_default", "dn_alt", "dn_edges"])
@pytest.mark.parametrize("field", (*FIELDS, "all_default"))
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field, case):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--write")
    icon_gaps.check(gaps[field][case], GAPS[field][case])


def test_every_switch_has_a_recorded_gap():
    for field in FIELDS:
        assert any(GAPS[field].values()), field


@pytest.mark.parametrize("land", [True, False])
@pytest.mark.parametrize("p_band, cfg, scale", [
    (79000.0, DEFAULT, 1.0e8),                                      # inside the 800 hPa band
    (9990.0, EDGES._replace(cn1sea=0.0), 1.0e8 * np.exp(-63.0)),    # inside the 100 hPa band, cn1 = 0
])
def test_gradient_through_each_switch(p_band, cfg, scale, land):
    def f(s):                       # both the argument and the value of order 1
        return _column(p_band * s, land, cfg)[0] / scale

    s = jnp.ones(1)
    g = jax.grad(f)(s)
    assert np.isfinite(g).all() and abs(float(g[0])) > 1e-2
    check_grads(f, (s,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    # the hard form has another slope there, so the test sees the smoothing
    hard = cfg._replace(**adn.ICON_AES_DROPLET_NUMBER_HARD_LIMIT)
    g_hard = jax.grad(lambda s: _column(p_band * s, land, hard)[0] / scale)(s)
    assert abs(float(g[0] - g_hard[0])) > 1e-2 * abs(float(g[0]))


@pytest.mark.parametrize("lo, hi, cfg", [(78000.0, 80500.0, DEFAULT), (9890.0, 10110.0, EDGES._replace(cn1sea=0.0))])
@pytest.mark.parametrize("land", [True, False])
def test_default_is_c1_across_both_bands(lo, hi, cfg, land):
    """No jump of value or slope inside a band or at its edges (about 78416, 80000; 9900.5, 10100.5 Pa):
    between two grid points the slope changes by less than 0.15 % of its maximum, at a kink by more than 25 %."""
    p = jnp.linspace(lo, hi, 4001)
    n = np.asarray(_column(p, land, cfg))
    g = np.asarray(jax.grad(lambda p: _column(p, land, cfg).sum())(p))
    assert np.abs(np.diff(g)).max() < 0.02 * np.abs(g).max()
    assert np.abs(np.diff(n)).max() < 1.1 * np.abs(g).max() * float(p[1] - p[0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gradient_is_finite_at_twelve_pressures(dtype):
    """p = 0 and next to it, both switch points with their neighbours in ``dtype``, one point
    inside each band, sea level."""
    edge = [np.nextafter(dtype(x), dtype(y)) for x in (1e4, 8e4) for y in (0.0, x, 1e6)]
    p = jnp.array([0.0, np.finfo(dtype).tiny, 1e-3, *edge, 9990.0, 79000.0, 101325.0], dtype)
    for cfg in (DEFAULT, EDGES):
        for land in (True, False):
            g = jax.grad(lambda p: _column(p, land, cfg).sum())(p)
            assert np.isfinite(np.asarray(g)).all()
            assert float(g[0]) == 0.0


def test_default_stays_between_cn1_and_cn2():
    p = jnp.arange(0.0, 110000.0, 7.0)
    for land, lo, hi in ((True, 20e6, 180e6), (False, 20e6, 80e6)):
        n = np.asarray(_column(p, land, DEFAULT))
        assert n.min() >= lo and n.max() <= hi
        assert (np.diff(n) >= -1e-6).all()                  # monotone: more droplets at higher pressure


def test_eager_vs_jit_parity_at_the_default():
    z = np.load(PV / "banked" / "dn_edges.npz")
    a = tuple(jnp.asarray(z[k]) for k in ("in_pfull", "in_sftlf", "in_sftgif"))
    with jax.disable_jit():
        eager = adn.icon_aes_droplet_number(*a, EDGES)
    np.testing.assert_allclose(eager, jax.jit(lambda *x: adn.icon_aes_droplet_number(*x, EDGES))(*a),
                               rtol=1e-9, atol=0.0)          # the capped land output is 9.6e-20
