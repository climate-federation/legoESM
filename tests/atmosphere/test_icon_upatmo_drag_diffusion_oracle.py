"""ICON's upper-atmosphere drag, diffusion, friction and interface arithmetic (physics/icon_upatmo_drag_diffusion.py)
against the compiled ICON routines, at the hard limit (widths 0); the smooth default: test_icon_upatmo_drag_diffusion_smooth.py.

The calls banked in .physics-validator/icon_oracle/upatmo_drag_diffusion_inputs/banked must be reproduced byte for byte, but for
13 for which ICON has no result (CASES).  The comparison needs glibc's exp / log / sin / tan / atan and fixed XLA flags, so it runs in a subprocess (port/compare_port.py).
"""
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import icon_upatmo_drag_diffusion as up

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_drag_diffusion_inputs"
BANK = PV / "banked" / "fixtures"
# arrays compared; calls refused (invalid activity, Exner tendency from nothing); calls with ICON's small-pivot error return
CASES = dict(constants=(3, 0, 0), iondrag_columns=(18, 0, 0), iondrag_edges=(15, 0, 0), iondrag_options=(36, 4, 0), iondrag_55km=(9, 0, 0),
             vdfmol_columns=(12, 0, 0), vdfmol_options=(48, 0, 0), vdfmol_edges=(12, 0, 0), vdfmol_one_tracer=(4, 0, 0),
             vdfmol_no_tracer=(4, 0, 0), vdfmol_klev2=(4, 0, 0), vdfmol_klev1=(4, 0, 0), vdfmol_small_pivot=(8, 0, 8),
             fric_columns=(3, 0, 0), fric_options=(21, 0, 0), fric_edges=(3, 0, 0), fric_klev2=(3, 0, 0), fric_klev1=(3, 0, 0),
             air_columns=(18, 0, 0), gas_columns=(8, 0, 0), gas_klev1=(4, 0, 0), gas_signed_zero=(4, 0, 0), setup_ramp=(9, 0, 0), merge=(8, 0, 0), exner=(9, 1, 0),
             qv_update=(8, 0, 0), qv_update_signed_zero=(1, 0, 0), chain=(16, 0, 0))


def _verdict(counts):
    return "{} arrays compared, {} calls refused, {} calls with ICON's error return left out".format(*counts)


@pytest.fixture(scope="module")
def lines():
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), "--mutants"],
                       env=env, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return [x for x in r.stdout.splitlines() if x.startswith("RESULT")]


@pytest.mark.parametrize("case", CASES)
def test_hard_form_is_bitwise(lines, case):
    assert f"RESULT {case}: {_verdict(CASES[case])} -> BITWISE" in lines


def test_every_case_of_the_bank_is_compared(lines):
    assert {f.stem for f in BANK.glob("*.npz")} == set(CASES)
    total = [sum(x) for x in zip(*CASES.values(), strict=True)]
    assert f"RESULT port-vs-oracle: {_verdict(total)}, 0 differences -> ALL BITWISE" in lines


def test_every_planted_change_is_seen(lines, cp):
    n = len(cp.MUTANTS)
    assert n == 64 and lines[-1] == f"RESULT mutants: {n} of {n} planted changes are seen -> ALL SEEN"


def test_the_bank_is_the_one_of_the_manifest():
    want = dict(reversed(x.split()) for x in (PV / "banked" / "manifest.txt").read_text().splitlines() if "  fixtures/" in x)
    assert want == {f"fixtures/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in BANK.iterdir()}


def test_the_shipped_module_uses_jax_functions():
    """the comparison replaces these five, so it cannot see a wrong one"""
    assert (up._exp, up._log, up._sin, up._tan, up._atan) == (jnp.exp, jnp.log, jnp.sin, jnp.tan, jnp.arctan)


@pytest.fixture(scope="module")
def cp():
    spec = importlib.util.spec_from_file_location("upatmo_drag_compare_port", PV / "port" / "compare_port.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_comparison_sees_single_bits(cp):
    x = np.array([[1.0, 0.0, np.nan, 2.0]])
    assert cp.difference(x.copy(), x) is None
    assert cp.difference(np.where(np.isnan(x), -np.nan, x), x) is None           # the payload of a NaN is not compared
    for other in ([[1.0, -0.0, np.nan, 2.0]], [[1.0, 5e-324, np.nan, 2.0]], [[1.0, 0.0, np.nan, np.nextafter(2.0, 3.0)]],
                  [[1.0, 0.0, 0.0, 2.0]], [[np.nan, 0.0, np.nan, 2.0]]):
        assert cp.difference(np.array(other), x)
    assert cp.difference(x[:, :3], x) and cp.difference(x.astype(np.float32), x)


def _columns(dtype=np.float64, shape=(2, 3, 6)):
    """Plausible air between about 100 and 200 km."""
    rng, one = np.random.default_rng(0), np.ones(shape)
    ph = np.cumsum(10.0 ** rng.uniform(-4.0, -3.0, (*shape[:-1], shape[-1] + 1)), axis=-1)
    a = dict(t=rng.uniform(200.0, 900.0, shape), u=rng.uniform(-90.0, 90.0, shape), v=rng.uniform(-90.0, 90.0, shape),
             q=rng.uniform(1e-7, 1e-5, shape), p=0.5 * (ph[..., 1:] + ph[..., :-1]), ph=ph, g=9.4 * one, am=28.0 * one, cp=1005.0 * one,
             phi=9.4 * np.linspace(2.0e5, 1.0e5, shape[-1]) * one, lat=rng.uniform(-1.2, 1.2, shape[:-1]),
             zz=np.linspace(9.0e4, 6.0e4, shape[-1]) * one, m=np.diff(ph, axis=-1) / 9.4)
    return {k: jnp.asarray(x, dtype) for k, x in a.items()}


def _everything(a, dt=300.0):
    ion = up.icon_ion_drag(a["u"], a["v"], a["q"], a["g"], a["phi"], a["cp"], a["lat"], dt)
    dif = up.icon_molecular_diffusion(a["t"], a["t"], a["u"], a["v"], {"qv": a["q"], "more": [a["u"]]}, a["p"], a["ph"], a["g"], a["am"], dt)
    fri = up.icon_friction_heating(a["t"], a["t"], a["u"], a["v"], a["p"], a["ph"], a["g"], a["am"], a["cp"],
                                   config=up.IconUpatmoDragConfig(heat_from_conduction=True))
    mass, cp = up.icon_dry_air_mass_and_cp(a["q"], a["q"], a["q"], a["m"], kstart_moist=2)
    n2 = up.icon_n2_mass_mixing_ratio(*(0.1 * (1.0 + a["q"]) for _ in range(5)))
    eff = up.icon_shortwave_efficiency(a["zz"])
    total = up.icon_total_temperature_tendency(dif.dtdt, fri, ion.dtdt, *(1.0e-5 * a["t"],) * 7, eff, eff, drag_levels=(1, 4),
                                               radiation_levels=(2, 5))
    exner = up.icon_exner_tendency(a["q"] + 0.1, a["t"], a["q"], total, dif.tracers["qv"])
    return (*jax.tree.leaves(ion), *jax.tree.leaves(dif), fri, mass, cp, *up.icon_gas_columns("n2", n2, mass), eff,
            up.icon_upatmo_gravity(a["g"] / 9.5), total, exner, up.icon_vapour_update(a["q"], dif.tracers["qv"], a["m"], dt))


def test_leading_dimensions_and_dtype():
    """Any number of leading dimensions; float32 inputs give float32 results, also with x64 on."""
    a = _columns()
    whole, flat = _everything(a), _everything({k: x.reshape(6, *x.shape[2:]) for k, x in a.items()})
    for w, f in zip(whole, flat, strict=True):
        assert w.shape == (2, 3, 6) and w.dtype == np.float64 and np.isfinite(w).all() and (w != 0.0).any()
        np.testing.assert_allclose(w.reshape(6, 6), f, rtol=1e-12)               # not exact: XLA may split its loops differently
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in _everything(_columns(np.float32)))


def test_tracers_keep_their_structure_and_do_not_mix():
    a = _columns()

    def dif(tracers):
        return up.icon_molecular_diffusion(a["t"], a["t"], a["u"], a["v"], tracers, a["p"], a["ph"], a["g"], a["am"], 300.0).tracers
    both, zero = dif({"b": a["q"], "a": (a["u"], a["v"])}), dif({"b": 0.0 * a["q"], "a": (a["u"], a["v"])})
    assert jax.tree.structure(both) == jax.tree.structure({"b": 0, "a": (0, 0)}) and dif(()) == ()
    np.testing.assert_array_equal(both["b"], dif((a["q"],))[0])
    np.testing.assert_array_equal(both["a"][0], zero["a"][0])
    assert not np.asarray(zero["b"]).any() and np.asarray(both["b"]).any()


def test_every_pivot_of_the_diffusion_is_at_least_one(monkeypatch):
    """why ICON's error return for a vanishing pivot is not ported: pressure increases downward in the columns of the bank"""
    solve, pivots, x = up.thomas_solve, [], dict(np.load(BANK / "vdfmol_columns.npz"))

    def spy(a, b, c, d):
        a, b, c = (np.broadcast_to(v, d.shape) for v in (a, b, c))
        pivot = b[:, 0]
        pivots.append(pivot)
        for k in range(1, d.shape[1]):
            pivot = b[:, k] - a[:, k] * (c[:, k - 1] / pivot)                    # as ICON and the solver
            pivots.append(pivot)
        return solve(a, b, c, d)
    monkeypatch.setattr(up, "thomas_solve", spy)
    names = "ptm1 ptvm1 pum1 pvm1 pqm1 papm1 paphm1 grav amu".split()
    t, tv, u, v, q, p, ph, g, am = (jnp.asarray(x[f"in_{k}"]) for k in names)
    assert (np.diff(ph, axis=1) > 0.0).all() and (np.diff(p, axis=1) > 0.0).all()
    for dt in (60.0, 1800.0, 1.0e5):
        up.icon_molecular_diffusion(t, tv, u, v, (q[:, :, 0],), p, ph, g, am, dt)
    assert np.shape(pivots) == (3 * 4 * 45, 24) and np.isfinite(pivots).all() and np.min(pivots) >= 1.0


def test_the_defaults_are_those_of_icons_namelist():
    """mo_upatmo_nml.f90:279, :417, :416, mo_upatmo_phy_chemheat.f90:59; the comparison sets every option itself"""
    options = {k: v for k, v in up.IconUpatmoDragConfig()._asdict().items() if k not in up.ICON_UPATMO_DRAG_HARD_LIMIT}
    assert options == dict(solar_activity="norm", heat_from_conduction=False, thermodynamic_coupling="isochoric",
                           shortwave_efficiency_min=0.23)


def test_levels_outside_the_range_do_not_reach_the_gradient():
    a = _columns()
    cold = a["t"].at[..., 4:].set(0.0)                                           # division by zero, but not asked for
    for rates in ((a["t"], a["q"]), (a["t"], None)):
        g = jax.grad(lambda t: up.icon_exner_tendency(a["t"], t, a["q"], *rates, end_level=4).sum())(cold)  # noqa: B023
        assert np.isfinite(g).all() and (g[..., :4] != 0.0).all() and not np.asarray(g[..., 4:]).any()


def test_one_level_and_no_level_without_jit():
    """lax.scan refuses a loop of length 0 when jit is off"""
    a = _columns(shape=(2, 3, 1))
    with jax.disable_jit():
        assert up.icon_gas_columns("o2", a["q"], a["m"])[2].shape == (2, 3, 1)
        np.testing.assert_array_equal(up.icon_vapour_update(a["q"], a["q"], a["m"], 1.0, end_level=0), a["q"])
        assert all(x.shape == (2, 3, 1) for x in jax.tree.leaves(up.icon_molecular_diffusion(
            a["t"], a["t"], a["u"], a["v"], (a["q"],), a["p"], a["ph"], a["g"], a["am"], 1.0)))


def test_unknown_options_and_levels_raise():
    a = _columns()
    ion = (a["u"], a["v"], a["q"], a["g"], a["phi"], a["cp"], a["lat"], 300.0)
    fri = (a["t"], a["t"], a["u"], a["v"], a["p"], a["ph"], a["g"], a["am"], a["cp"])
    for cfg in (dict(solar_activity="transient"), dict(thermodynamic_coupling="isothermal")):
        cfg = up.IconUpatmoDragConfig(**cfg)
        for call in (lambda: up.icon_ion_drag(*ion, config=cfg), lambda: up.icon_friction_heating(*fri, config=cfg),
                     lambda: up.icon_exner_tendency(a["t"], a["t"], a["q"], a["t"], config=cfg),
                     lambda: up.icon_shortwave_efficiency(a["zz"], chemical_heating=False, config=cfg),
                     lambda: up.icon_ion_drag(*ion, start_level=5, end_level=2, config=cfg)):
            with pytest.raises(ValueError, match="IconUpatmoDragConfig"):
                call()
    with pytest.raises(ValueError, match="gas must be one of"):
        up.icon_gas_columns("ch4", a["q"], a["m"])
    with pytest.raises(ValueError, match="needs dtdt or dqvdt"):
        up.icon_exner_tendency(a["t"], a["t"], a["q"])
    for first, last in ((0, 3), (2, 7)):                                         # Fortran would leave the array
        with pytest.raises(ValueError, match="not inside 1 to 6"):
            up.icon_exner_tendency(a["t"], a["t"], a["q"], a["t"], start_level=first, end_level=last)
        with pytest.raises(ValueError, match="not inside 1 to 6"):
            up.icon_vapour_update(a["q"], a["q"], a["m"], 1.0, start_level=first, end_level=last)
    for first, last in ((1, 0), (5, 2), (9, 8)):                                 # an empty loop
        assert not np.asarray(up.icon_exner_tendency(a["t"], a["t"], a["q"], a["t"], start_level=first, end_level=last)).any()
        np.testing.assert_array_equal(up.icon_vapour_update(a["q"], a["q"], a["m"], 1.0, start_level=first, end_level=last), a["q"])
