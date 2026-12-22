"""Tier 1 (b, c): every conservation probe runs in fp64, steps the solver
the registry says, and stays within its committed budget (max drift over
the run); the budget table obeys the policy; planted failures are caught."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import jax
import pytest

from scripts.matrix.conservation_probes import PROBES, ProbeResult, run_probe
from tests.dycore_gate.checks import CEILING, check_budget_table, check_probe_result
from tests.dycore_gate.registry import REGISTRY
from tests.dycore_gate.test_budget_freeze import FROZEN_LEGACY, FROZEN_PENDING_TARGET

BUDGETS = json.loads(
    (Path(__file__).with_name("budgets.json")).read_text())["probes"]


def test_budget_table_policy():
    errs = check_budget_table(BUDGETS, FROZEN_LEGACY, set(PROBES),
                              FROZEN_PENDING_TARGET)
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("name", sorted(PROBES))
def test_probe_within_budget(name):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    result = run_probe(name)
    print(result)
    errs = check_probe_result(result, BUDGETS.get(name), REGISTRY,
                              FROZEN_LEGACY)
    assert not errs, "\n".join(errs)


def test_run_probe_uses_fp64_before_construction_and_restores_policy(monkeypatch):
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from scripts.matrix import conservation_probes as cp

    previous = get_policy()
    set_policy(PrecisionPolicy.fp32())
    try:
        def construct():
            assert get_policy() == PrecisionPolicy.fp64()
            return _ok()

        monkeypatch.setitem(cp.PROBES, "pe_latlon", construct)
        result = cp.run_probe("pe_latlon")
        assert result.status == "OK", result.notes
        assert get_policy() == PrecisionPolicy.fp32()

        def fail_construction():
            assert get_policy() == PrecisionPolicy.fp64()
            raise ValueError("planted constructor failure")

        monkeypatch.setitem(cp.PROBES, "pe_latlon", fail_construction)
        assert cp.run_probe("pe_latlon").status == "ERROR"
        assert get_policy() == PrecisionPolicy.fp32()
    finally:
        set_policy(previous)


# ---- planted failures -----------------------------------------------------

def _ok(name="pe_latlon", **kw):
    b = BUDGETS[name]
    base = ProbeResult(
        name=name,
        solver="legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid."
               "CGridLatLonPrimitiveEquationModel",
        variant=b["measured"]["variant"], mass_rel_max=0.5 * b["mass_rel_max"],
        energy_rel_max=0.5 * b["energy_rel_max"], mass_rel_end=0.0,
        energy_rel_end=0.0, n_steps=b["deck"]["n_steps"], wall=1.0, x64=True,
        energy_diagnostic=b["energy_diagnostic"], dt=b["deck"]["dt"],
        mass0=b["deck"]["mass0"], energy0=b["deck"]["energy0"],
        energy_raw_rel_max=0.5 * b.get("energy_raw_rel_max", b["energy_rel_max"]))
    return dataclasses.replace(base, **kw)


def _cube(**kw):
    b = BUDGETS["pe_cubed_sphere"]
    kw.setdefault("energy_component_rel_max",
                  list(b["measured"]["energy_component_rel_max"]))
    return _ok("pe_cubed_sphere", solver=b["measured"]["solver"], **kw)


def test_planted_fv3_energy_components_gated_separately():
    """The FV3 duo energy is the pair (H, te0_2d): te0_2d keeps its own
    (previous) limit, so a run where only te0_2d grows past it fails even
    though the pair's max is under the H-derived overall limit."""
    b = BUDGETS["pe_cubed_sphere"]
    lim_h, lim_te = b["energy_component_rel_max"]
    assert check_probe_result(_cube(), b, REGISTRY, FROZEN_LEGACY) == []
    bad = _cube(energy_rel_max=1.1 * lim_te,
                energy_component_rel_max=[0.5 * lim_h, 1.1 * lim_te])
    assert bad.energy_rel_max <= b["energy_rel_max"]
    errs = check_probe_result(bad, b, REGISTRY, FROZEN_LEGACY)
    assert any("component 1" in e for e in errs), errs
    errs = check_probe_result(_cube(energy_component_rel_max=[1e-9]), b,
                              REGISTRY, FROZEN_LEGACY)
    assert any("energy components measured" in e for e in errs), errs
    # the component limits are frozen: raising te0_2d's is refused
    t = _table(pe_cubed_sphere={**b, "energy_component_rel_max":
                                [lim_h, 2 * lim_te]})
    errs = check_budget_table(t, FROZEN_LEGACY, set(PROBES),
                              FROZEN_PENDING_TARGET)
    assert any("energy component limits" in e for e in errs), errs


def test_planted_baseline_result_passes():
    assert check_probe_result(_ok(), BUDGETS["pe_latlon"], REGISTRY,
                              FROZEN_LEGACY) == []


@pytest.mark.parametrize("kw,expect", [
    ({"mass_rel_max": 2.0 * BUDGETS["pe_latlon"]["mass_rel_max"]},
     "max mass drift"),
    ({"energy_rel_max": 2.0 * BUDGETS["pe_latlon"]["energy_rel_max"]},
     "max energy drift"),
    ({"energy_rel_max": math.nan}, "max energy drift nan"),
    ({"solver": "legoesm.atmosphere.dynamics.gcm.other.SomeOtherCore"},
     "registry says"),
    ({"x64": False}, "fp64"),
    ({"status": "ERROR", "notes": "boom"}, "probe status ERROR"),
    ({"state_changed": False}, "no-op"),
    ({"n_steps": 0}, "n_steps"),
    ({"n_steps": 5}, "the budget's deck"),          # a shorter run
    ({"dt": 1.0}, "the budget's deck"),
    # same label and step, a different grid/IC
    ({"mass0": 1.5 * BUDGETS["pe_latlon"]["deck"]["mass0"]}, "grid/IC changed"),
    ({"energy_diagnostic": "proxy"}, "energy diagnostic"),
    # same registered class, different variant: loses its frozen legacy debt
    ({"variant": "36x72L8 new-vertical-scheme"}, "legacy debt was frozen"),
])
def test_planted_probe_failures(kw, expect):
    errs = check_probe_result(_ok(**kw), BUDGETS["pe_latlon"], REGISTRY,
                              FROZEN_LEGACY)
    assert any(expect in e for e in errs), errs


def test_planted_wrong_duo_variant_fails():
    r = _ok("pe_cubed_sphere",
            solver="legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics."
                   "FV3DuoDynamicsModel",
            variant="hydrostatic=False km=32 eta=cam6_l32 C36")
    errs = check_probe_result(r, BUDGETS["pe_cubed_sphere"], REGISTRY,
                              FROZEN_LEGACY)
    assert any("not the registered 'hydrostatic=True'" in e for e in errs)


def test_planted_unbudgeted_probe_fails():
    errs = check_probe_result(_ok(), None, REGISTRY)
    assert any("no budget" in e for e in errs)


def _table(**override):
    t = {k: dict(v) for k, v in BUDGETS.items()}
    t.update(override)
    return t


@pytest.mark.parametrize("override,expect", [
    # a legacy limit raised above its frozen value
    ({"pe_latlon": {**BUDGETS["pe_latlon"],
                    "energy_rel_max": 10 * FROZEN_LEGACY["pe_latlon"][1]}},
     "legacy limit raised"),
    # a new core declared legacy
    ({"new_core": {"kind": "legacy", "mass_rel_max": 1e-14,
                   "energy_rel_max": 1e-10, "note": "x"}},
     "new legacy entry"),
    # a new core with a loose target
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-10,
                   "energy_rel_max": 1e-9, "note": "x", "source_sink": "none",
                   "energy_diagnostic": "exact"}},
     "target mass budget above"),
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-13,
                   "energy_rel_max": 5e-8, "note": "x", "source_sink": "none",
                   "energy_diagnostic": "exact"}},
     "target energy budget above"),
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-13,
                   "energy_rel_max": 1e-9, "note": "x",
                   "energy_diagnostic": "exact"}}, "source_sink"),
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-13,
                   "energy_rel_max": 1e-9, "note": "x", "source_sink": None,
                   "energy_diagnostic": "exact"}}, "source_sink"),
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-13,
                   "energy_rel_max": 1e-9, "note": "x", "source_sink": "none",
                   "energy_diagnostic": "proxy"}}, "exact energy diagnostic"),
    ({"new_core": {"kind": "target", "mass_rel_max": 1e-13,
                   "energy_rel_max": 2 * CEILING, "note": "x",
                   "source_sink": "none"}}, "ceiling"),
    ({"new_core": {"kind": "whatever", "mass_rel_max": 1e-13,
                   "energy_rel_max": 1e-9, "note": "x"}}, "kind"),
])
def test_planted_budget_table_failures(override, expect):
    probes = set(PROBES) | {"new_core"}
    errs = check_budget_table(_table(**override), FROZEN_LEGACY, probes)
    assert any(expect in e for e in errs), errs


_PS = BUDGETS["pe_speedy"]


@pytest.mark.parametrize("override,expect", [
    # a new core self-declaring pending improvement
    ({"new_core": {**_PS}}, "new pending-improvement target"),
    # the frozen pending limit raised
    ({"pe_speedy": {**_PS, "mass_rel_max": 2 * _PS["mass_rel_max"]}},
     "pending-improvement limit raised"),
    # the frozen pending entry re-bound to another core / variant
    ({"pe_speedy": {**_PS, "measured": {**_PS["measured"],
                                        "variant": "T42L8 cfg=0"}}},
     "pending-improvement identity"),
    ({"pe_speedy": {**_PS, "source_sink": ""}}, "attribution statement"),
    # the flag only as true on a target
    ({"pe_speedy": {**_PS, "pending_improvement": "yes"}},
     "pending_improvement only"),
    ({"pe_latlon": {**BUDGETS["pe_latlon"], "pending_improvement": True}},
     "pending_improvement only"),
])
def test_planted_pending_target_failures(override, expect):
    probes = set(PROBES) | {"new_core"}
    errs = check_budget_table(_table(**override), FROZEN_LEGACY, probes,
                              FROZEN_PENDING_TARGET)
    assert any(expect in e for e in errs), errs


def test_pending_target_needs_the_frozen_list():
    """Without the frozen list the same table fails (the exemption is the
    list, not the flag)."""
    assert check_budget_table(BUDGETS, FROZEN_LEGACY, set(PROBES),
                              FROZEN_PENDING_TARGET) == []
    errs = check_budget_table(BUDGETS, FROZEN_LEGACY, set(PROBES))
    assert any("pe_speedy: new pending-improvement" in e for e in errs), errs


# ---- the integration loop itself (driven with a toy core) -----------------

class _Toy:
    """A toy 'core': step multiplies the state by the next schedule value."""

    config = {"scheme": "toy"}

    def __init__(self, schedule):
        self.schedule = list(schedule)

    def step(self, state, dt):
        import jax.numpy as jnp
        f = self.schedule.pop(0)
        return state * jnp.float64(f)


def _toy_run(schedule, state=None, evolving=None, diags=None, **kw):
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate
    core = _Toy(schedule)
    return integrate("toy", model=core, variant="",
                     state=jnp.ones(3, jnp.float64) if state is None else state,
                     evolving=evolving or (lambda s: (s,)),
                     diags=diags or (lambda s: (s.sum(), s.sum())),
                     n_steps=len(schedule), dt=1.0, **kw)


def test_integrate_tracks_the_max_not_the_end():
    r = _toy_run([1.0 + 1e-6, 1.0 / (1.0 + 1e-6)])
    assert r.mass_rel_max == pytest.approx(1e-6, rel=1e-6)
    assert r.mass_rel_end < 1e-12


def test_integrate_latches_a_transient_nan():
    r = _toy_run([float("nan"), 1.0, 1.0])
    assert math.isnan(r.mass_rel_max) and math.isnan(r.energy_rel_max)


def test_integrate_latches_a_recovered_nan_in_an_unobserved_leaf():
    """Leaf 1 goes NaN then recovers; the integrals read leaf 0 only."""
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Recovering:
        config = {'scheme': 'toy'}

        n = 0

        def step(self, s, dt):
            self.n += 1
            leaf = jnp.full(2, jnp.nan) if self.n == 1 else jnp.ones(2)
            return (s[0] * 1.0000001, leaf.astype(jnp.float64))
    r = integrate("toy", model=Recovering(), variant="",
                  state=(jnp.ones(2, jnp.float64), jnp.ones(2, jnp.float64)),
                  evolving=lambda s: (s[0],),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=3, dt=1.0)
    assert math.isnan(r.mass_rel_max)
    assert Recovering().step((jnp.ones(2), jnp.ones(2)), 1.0)[1][0] != 1.0


def test_integrate_flags_a_noop_step():
    assert _toy_run([1.0, 1.0]).state_changed is False


def test_integrate_flags_an_auxiliary_only_update():
    """Only an auxiliary leaf changes; the declared prognostic does not."""
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class AuxOnly:
        config = {'scheme': 'toy'}

        def step(self, s, dt):
            return (s[0], s[1] + 1.0)
    r = integrate("toy", model=AuxOnly(), variant="",
                  state=(jnp.ones(2, jnp.float64), jnp.zeros(2, jnp.float64)),
                  evolving=lambda s: (s[0],),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=1, dt=1.0)
    assert r.state_changed is False


def test_integrate_refuses_an_instance_step_override():
    """An instance attribute named ``step`` (production would run it, the
    probe runs the class step) is refused outright."""
    core = _Toy([2.0])
    core.step = lambda s, dt: s                      # spoofed no-op
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate
    with pytest.raises(RuntimeError, match="instance-level step"):
        integrate("toy", model=core, variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=1, dt=1.0)


def test_integrate_refuses_ambiguous_solver():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate
    with pytest.raises(ValueError, match="model OR step_fn"):
        integrate("toy", model=_Toy([1.0]), solver="legoesm.x.Claimed",
                  variant="", state=jnp.ones(3, jnp.float64),
                  evolving=lambda s: (s,), diags=lambda s: (s.sum(), s.sum()),
                  n_steps=1, dt=1.0)


def test_integrate_rejects_fp32_state():
    import jax.numpy as jnp
    with pytest.raises(TypeError, match="non-fp64"):
        _toy_run([1.0], state=jnp.ones(3, jnp.float32))


def test_integrate_energy_components_cannot_cancel():
    # heat gains what salt loses: a summed proxy would read 0
    import jax.numpy as jnp
    r = _toy_run([1.0 + 1e-6], state=jnp.ones(2, jnp.float64),
                 diags=lambda s: (s.sum(), (s[0], 2.0 - s[1])))
    assert r.energy_rel_max == pytest.approx(1e-6, rel=1e-6)


def test_integrate_refuses_an_active_fixer():
    from typing import NamedTuple

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Cfg(NamedTuple):
        fix_mass: bool = True
        dt: float = 1.0

    class Fixed(_Toy):
        config = Cfg()
    with pytest.raises(RuntimeError, match="fixers ON"):
        integrate("toy", model=Fixed([1.0]), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=1, dt=1.0)


def test_integrate_accepts_an_exact_periodic_return():
    """Advance then return exactly to the initial state: every step moved,
    so it is not a stall (round-8 false positive)."""
    r = _toy_run([2.0, 0.5])
    assert r.state_changed is True


def test_integrate_needs_a_config_and_digests_it():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class NoCfg:
        def step(self, s, dt):
            return s * 2.0
    with pytest.raises(ValueError, match="exposes no config"):
        integrate("toy", model=NoCfg(), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=1, dt=1.0)

    class A(_Toy):
        config = {"semi_implicit": True}

    class B(_Toy):
        config = {"semi_implicit": False}

    def run(cls):
        return integrate("toy", model=cls([2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=1, dt=1.0)
    va, vb = run(A).variant, run(B).variant
    assert va.startswith("T21 cfg=") and va != vb   # flipped scheme switch


def test_active_fixers_sees_plain_classes_numpy_and_defaults():
    import numpy as np

    from scripts.matrix.conservation_probes import active_fixers

    class Plain:
        def __init__(self):
            self.fix_mass = True
    assert active_fixers(Plain()) == ["fix_mass"]
    assert active_fixers({"energy_fixer": np.bool_(True)}) == ["energy_fixer"]
    assert active_fixers({"fix_mass": np.int64(1)}) == ["fix_mass"]

    def adapter(state, dt, fix_mass=True):
        return state
    assert active_fixers(adapter) == ["fix_mass"]
    assert active_fixers({"fix_mass": np.bool_(False)}) == []


def test_integrate_flags_a_core_that_advances_once_then_stalls():
    r = _toy_run([1.0 + 1e-6] + [1.0] * 19)
    assert r.state_changed is False


def test_active_fixers_sees_mappings_and_namespaces():
    from types import SimpleNamespace

    from scripts.matrix.conservation_probes import active_fixers
    assert active_fixers({"fix_mass": True}) == ["fix_mass"]
    assert active_fixers(SimpleNamespace(cfg={"energy_fixer": 1})) == [
        "cfg.energy_fixer"]
    assert active_fixers(SimpleNamespace(cfg={"fix_mass": False})) == []


def test_integrate_flags_a_float_to_int_prognostic():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Demotes:
        config = {'scheme': 'toy'}

        def step(self, s, dt):
            return (s[0] * 1.0000001, jnp.round(s[1] + 1).astype(jnp.int64))
    r = integrate("toy", model=Demotes(), variant="",
                  state=(jnp.ones(2, jnp.float64), jnp.ones(2, jnp.float64)),
                  evolving=lambda s: (s[0],),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=2, dt=1.0)
    assert math.isnan(r.mass_rel_max)


def test_integrate_flags_one_field_stalling_while_others_advance():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class OneStalls:
        config = {"scheme": "toy"}
        n = 0

        def step(self, s, dt):
            self.n += 1
            salt = s[1] * 1.001 if self.n <= 2 else s[1]     # stalls at 3
            return (s[0] * 1.001, salt)
    r = integrate("toy", model=OneStalls(), variant="",
                  state=(jnp.ones(2, jnp.float64), jnp.ones(2, jnp.float64)),
                  evolving=lambda s: (s[0], s[1]),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=5, dt=1.0)
    assert r.state_changed is False


def test_integrate_allows_a_driven_field_to_start_on_step_two():
    """From rest, salt advected by a flow that starts at zero first moves on
    step 2 (the cube ocean probe); that is not a stall."""
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Driven:
        config = {"scheme": "toy"}
        n = 0

        def step(self, s, dt):
            self.n += 1
            salt = s[1] if self.n == 1 else s[1] * 1.001
            return (s[0] * 1.001, salt)
    r = integrate("toy", model=Driven(), variant="",
                  state=(jnp.ones(2, jnp.float64), jnp.ones(2, jnp.float64)),
                  evolving=lambda s: (s[0], s[1]),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=4, dt=1.0)
    assert r.state_changed is True


def test_integrate_scans_the_stepping_callables_defaults():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class DefaultFixer:
        config = {"scheme": "toy"}

        def step(self, s, dt, fix_mass=True):
            return s * 2.0
    with pytest.raises(RuntimeError, match="step default fix_mass"):
        integrate("toy", model=DefaultFixer(), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)

    def fn_step(s, dt, anchor_mass_to_initial=True):
        return s * 2.0
    with pytest.raises(RuntimeError, match="step default"):
        integrate("toy", step_fn=fn_step, solver="legoesm.x.fn",
                  config={"scheme": "toy"}, variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)


def test_config_digest_sees_repr_hidden_fields():
    import dataclasses

    from scripts.matrix.conservation_probes import config_digest

    @dataclasses.dataclass
    class Cfg:
        order: int = 3
        semi_implicit: bool = dataclasses.field(default=True, repr=False)
    assert repr(Cfg()) == repr(Cfg(semi_implicit=False))
    assert config_digest(Cfg()) != config_digest(Cfg(semi_implicit=False))


@pytest.mark.parametrize("kind", ["dict", "namedtuple", "dataclass", "namespace"])
def test_config_digest_omits_only_unset_fields(kind):
    import dataclasses
    from collections import namedtuple
    from types import SimpleNamespace

    from scripts.matrix.conservation_probes import config_digest

    def config(**fields):
        if kind == "dict":
            return fields
        if kind == "namedtuple":
            return namedtuple("Cfg", fields)(**fields)
        if kind == "dataclass":
            return dataclasses.make_dataclass(
                "Cfg", [(k, object) for k in fields])(**fields)
        return SimpleNamespace(**fields)

    original = config(scheme="rk3")
    unset = config(scheme="rk3", option=None)
    set_value = config(scheme="rk3", option=False)
    assert config_digest(original) == config_digest(unset)
    assert config_digest(unset) != config_digest(set_value)  # None -> value
    assert config_digest(set_value) != config_digest(unset)  # value -> None
    # None list/tuple elements are positional values, not unset fields.
    assert config_digest([None, 1]) != config_digest([1])


def test_integrate_latches_a_python_scalar_nan():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class ScalarNaN:
        config = {"scheme": "toy"}
        n = 0

        def step(self, s, dt):
            self.n += 1
            return (s[0] * 1.001, float("nan") if self.n == 1 else 1.0)
    r = integrate("toy", model=ScalarNaN(), variant="",
                  state=(jnp.ones(2, jnp.float64), 1.0),
                  evolving=lambda s: (s[0],),
                  diags=lambda s: (s[0].sum(), s[0].sum()), n_steps=3, dt=1.0)
    assert math.isnan(r.mass_rel_max)


def test_budget_policy_needs_two_steps():
    t = {k: dict(v) for k, v in BUDGETS.items()}
    t["pe_latlon"] = {**t["pe_latlon"],
                      "deck": {**t["pe_latlon"]["deck"], "n_steps": 1}}
    errs = check_budget_table(t, FROZEN_LEGACY, set(t))
    assert any("n_steps >= 2" in e for e in errs)


def test_integrate_sees_fixers_in_lists_wrappers_and_delegated_cores():
    import functools

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def run(**kw):
        return integrate("toy", variant="", state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0, **kw)

    class ListCfg(_Toy):
        config = {"schemes": [{"fix_mass": True}]}
    with pytest.raises(RuntimeError, match="schemes.0.fix_mass"):
        run(model=ListCfg([2.0, 2.0]))

    def core(s, dt, energy_fixer=True):            # delegated core default
        return s * 2.0

    def delegating(s, dt):
        return core(s, dt)
    with pytest.raises(RuntimeError, match="energy_fixer"):
        run(step_fn=delegating, solver="legoesm.x.fn", config={"k": 1})

    def inner(s, dt):
        return s * 2.0

    @functools.wraps(inner)
    def wrapper(s, dt, fix_mass=True):             # wrapper's own default
        return inner(s, dt)
    with pytest.raises(RuntimeError, match="fix_mass"):
        run(step_fn=wrapper, solver="legoesm.x.fn", config={"k": 1})


def test_config_digest_preserves_key_types_and_refuses_object_arrays():
    import numpy as np

    from scripts.matrix.conservation_probes import config_digest
    assert config_digest({1: "x"}) != config_digest({"1": "x"})
    with pytest.raises(ValueError, match="object-dtype"):
        config_digest({"a": np.array([object()], dtype=object)})


def _helper_with_fixer(s, fix_mass=True):
    return s * 2.0


def test_integrate_sees_module_helper_defaults_and_array_switches():
    import jax.numpy as jnp
    import numpy as np

    from scripts.matrix.conservation_probes import integrate

    class CallsHelper:
        config = {"scheme": "toy"}

        def step(self, s, dt):
            return _helper_with_fixer(s)
    with pytest.raises(RuntimeError, match="fix_mass"):
        integrate("toy", model=CallsHelper(), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)

    class ArraySwitch(_Toy):
        config = {"fix_mass": np.array(True)}
    with pytest.raises(RuntimeError, match="fix_mass"):
        integrate("toy", model=ArraySwitch([2.0, 2.0]), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)


def test_function_core_needs_observed_calls_of_the_claimed_solver():
    import types

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import count_calls, integrate
    mod = types.ModuleType("fake_cores")

    def real_core(s, dt):
        return s * 2.0

    def other_core(s, dt):
        return s * 2.0
    real_core.__module__ = other_core.__module__ = "fake_cores"
    real_core.__qualname__, other_core.__qualname__ = "real_core", "other_core"
    mod.real_core, mod.other_core = real_core, other_core
    kw = dict(variant="", state=jnp.ones(3, jnp.float64),
              evolving=lambda s: (s,), diags=lambda s: (s.sum(), s.sum()),
              n_steps=2, dt=1.0, config={"k": 1})
    with pytest.raises(ValueError, match="needs calls="):
        integrate("toy", step_fn=lambda s, dt: mod.real_core(s, dt),
                  solver="fake_cores.real_core", **kw)
    with count_calls(mod, "real_core") as calls:
        # claims real_core but advances with other_core
        with pytest.raises(RuntimeError, match="exactly once"):
            integrate("toy", step_fn=lambda s, dt: mod.other_core(s, dt),
                      solver="fake_cores.real_core", calls=calls, **kw)
        r = integrate("toy", step_fn=lambda s, dt: mod.real_core(s, dt),
                      solver="fake_cores.real_core", calls=calls, **kw)
    assert r.solver == "fake_cores.real_core"
    with count_calls(mod, "other_core") as calls:
        with pytest.raises(ValueError, match="needs calls="):
            integrate("toy", step_fn=lambda s, dt: mod.other_core(s, dt),
                      solver="fake_cores.real_core", calls=calls, **kw)


def test_variant_digest_covers_step_defaults():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def make(flag):
        # the SAME callable (module, qualname, code); only a default differs
        class Core(_Toy):
            def step(self, s, dt, semi_implicit=flag):
                return _Toy.step(self, s, dt)
        return Core
    core_a, core_b = make(True), make(False)
    assert core_a.step.__qualname__ == core_b.step.__qualname__

    def run(cls):
        return integrate("toy", model=cls([2.0, 2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)
    assert run(core_a).variant != run(core_b).variant


def test_roundoff_only_update_is_not_evolution():
    r = _toy_run([1.0 + 2e-16, 1.0 + 2e-16])
    assert r.state_changed is False


def test_frozen_identity_must_match_the_budgets_measured_identity():
    b = {**BUDGETS["pe_latlon"],
         "measured": {**BUDGETS["pe_latlon"]["measured"],
                      "solver": "legoesm.x.Replacement"}}
    errs = check_probe_result(_ok(), b, REGISTRY, FROZEN_LEGACY)
    assert any("disagrees with the budget's measured identity" in e
               for e in errs)
    t = {k: dict(v) for k, v in BUDGETS.items()}
    t["pe_latlon"] = b
    assert any("measured identity" in e
               for e in check_budget_table(t, FROZEN_LEGACY, set(t)))


def test_borrowed_step_implementation_changes_the_variant():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Other(_Toy):
        def step(self, s, dt):
            return s * 2.0

    class Approved(_Toy):
        pass

    class Borrowing(_Toy):
        step = Other.step

    def run(cls):
        return integrate("toy", model=cls([2.0, 2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)
    assert run(Approved).variant != run(Borrowing).variant


_GLOBAL_FIX = {"energy_fixer": True}


def _helper_reading_global(s):
    return s * 2.0 if _GLOBAL_FIX["energy_fixer"] else s


def test_integrate_sees_global_switches_a_step_reads():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class ReadsGlobal:
        config = {"scheme": "toy"}

        def step(self, s, dt):
            return _helper_reading_global(s)
    with pytest.raises(RuntimeError, match="energy_fixer"):
        integrate("toy", model=ReadsGlobal(), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)


def test_counted_core_defaults_enter_the_variant():
    import types

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import count_calls, integrate

    def variant_for(order):
        mod = types.ModuleType("fake_cores2")

        def core(s, dt, order=order):
            return s * 2.0
        core.__module__, core.__qualname__ = "tests.fake_cores2", "core"
        mod.core = core
        with count_calls(mod, "core") as calls:
            return integrate("toy", step_fn=lambda s, dt: mod.core(s, dt),
                             solver="tests.fake_cores2.core", calls=calls,
                             config={"k": 1}, variant="",
                             state=jnp.ones(3, jnp.float64),
                             evolving=lambda s: (s,),
                             diags=lambda s: (s.sum(), s.sum()),
                             n_steps=2, dt=1.0).variant
    assert variant_for(3) != variant_for(5)


def test_fixer_and_scheme_defaults_in_self_delegates():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def run(cls):
        return integrate("toy", model=cls([2.0, 2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)

    class Fixes(_Toy):
        def step(self, s, dt):
            return self._advance(s, dt)

        def _advance(self, s, dt, fix_mass=True):
            return _Toy.step(self, s, dt)
    with pytest.raises(RuntimeError, match="fix_mass"):
        run(Fixes)

    def make(order):
        class Delegating(_Toy):
            def step(self, s, dt):
                return self._advance(s, dt)

            def _advance(self, s, dt, remap_order=order):
                return _Toy.step(self, s, dt)
        return Delegating
    assert run(make(1)).variant != run(make(2)).variant


def test_callsite_fixer_keyword_is_rejected():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def advance(s, dt, fix_mass=False):
        return s * 2.0

    class PassesFixer(_Toy):
        def step(self, s, dt):
            return advance(s, dt, fix_mass=True)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        integrate("toy", model=PassesFixer([2.0, 2.0]), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)


def test_hardcoded_selector_in_a_delegate_changes_the_variant(tmp_path):
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def make(order_src):
        ns = {"_Toy": _Toy}
        source = ("class Core(_Toy):\n"
             "    def step(self, s, dt):\n"
             "        return self._remap(s, dt)\n"
             "    def _remap(self, s, dt):\n"
             f"        order = {order_src}\n"
             "        return _Toy.step(self, s, dt)\n")
        path = tmp_path / f"selector{order_src}.py"
        path.write_text(source)
        exec(compile(source, str(path), "exec", dont_inherit=True), ns)
        ns["Core"].__module__ = "tests.dycore_gate.fake"
        ns["Core"].step.__module__ = "tests.dycore_gate.fake"
        ns["Core"]._remap.__module__ = "tests.dycore_gate.fake"
        return ns["Core"]

    def run(cls):
        return integrate("toy", model=cls([2.0, 2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)
    assert run(make("3")).variant != run(make("5")).variant


def test_planted_short_target_deck_fails():
    base = {"kind": "target", "mass_rel_max": 1e-13, "energy_rel_max": 1e-9,
            "note": "x", "source_sink": "none", "energy_diagnostic": "exact",
            "measured": {"solver": "legoesm.x.Y", "variant": ""}}
    t = {k: dict(v) for k, v in BUDGETS.items()}
    t["sw_new"] = {**base, "deck": {"n_steps": 20, "dt": 1.0}}
    errs = check_budget_table(t, FROZEN_LEGACY, set(t))
    assert any("shorter than the reviewed minimum" in e for e in errs), errs
    t["sw_new"] = {**base, "deck": {"n_steps": 20, "dt": 600.0}}
    errs = check_budget_table(t, FROZEN_LEGACY, set(t))
    assert not any("reviewed minimum" in e for e in errs), errs


def test_partial_bound_fixer_and_module_selector_values():
    import functools
    import types

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def run(mod):
        class Core(_Toy):
            def step(self, s, dt):
                return mod.advance(s, dt) * mod.REMAP_ORDER
        Core.step.__module__ = "tests.dycore_gate.fake_sel"
        return integrate("toy", model=Core([2.0, 2.0]), variant="T21",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0)

    def advance_impl(s, dt, fix_mass=False):
        return s * 2.0
    advance_impl.__module__ = "tests.dycore_gate.fake_sel"

    def make(fix, order):
        mod = types.ModuleType("tests.dycore_gate.fake_sel")
        mod.advance = functools.partial(advance_impl, fix_mass=fix)
        mod.REMAP_ORDER = order
        return mod
    with pytest.raises(RuntimeError, match="partial-bound fix_mass"):
        run(make(True, 1))
    assert run(make(False, 1)).variant != run(make(False, 2)).variant


def test_positional_partial_and_named_switch_fixers_are_rejected():
    import functools
    import types

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def advance(s, dt, fix_mass=False):
        return s * 2.0

    def run(cls):
        return integrate("toy", model=cls([2.0, 2.0]), variant="",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0)
    bound = functools.partial(advance, 1.0, 2.0, True)   # fix_mass by position

    class Positional(_Toy):
        def step(self, s, dt):
            return bound()
    with pytest.raises(RuntimeError, match="partial-bound fix_mass"):
        run(Positional)

    options = types.SimpleNamespace(FIX_MASS=True)

    class NamedSwitch(_Toy):
        def step(self, s, dt):
            return advance(s, dt, fix_mass=options.FIX_MASS)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        run(NamedSwitch)

    class PositionalCall(_Toy):
        def step(self, s, dt):
            return advance(s, dt, True)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        run(PositionalCall)


def test_self_method_positional_fixer_and_instance_step_are_rejected():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def run(model):
        return integrate("toy", model=model, variant="",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0)

    class SelfPositional(_Toy):
        def step(self, s, dt):
            return self._advance(s, dt, True)

        def _advance(self, s, dt, fix_mass=False):
            return _Toy.step(self, s, dt)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        run(SelfPositional([2.0, 2.0]))

    m = _Toy([2.0, 2.0])
    m.step = lambda s, dt: _Toy.step(m, s, dt) + 1.0
    with pytest.raises(RuntimeError, match="instance-level step"):
        run(m)


def test_constructor_cached_partial_fixer_is_rejected():
    import functools

    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    class Cached(_Toy):
        def __init__(self, schedule):
            super().__init__(schedule)
            self._advance = functools.partial(self._advance, fix_mass=True)

        def step(self, s, dt):
            return self._advance(s, dt)

        def _advance(self, s, dt, fix_mass=False):
            return _Toy.step(self, s, dt)
    with pytest.raises(RuntimeError, match="partial-bound fix_mass"):
        integrate("toy", model=Cached([2.0, 2.0]), variant="",
                  state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                  diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)


def test_round19_planted_evasions():
    import jax
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def run(model, variant=""):
        return integrate("toy", model=model, variant=variant,
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0)

    @jax.jit
    def jitted(s, fix_mass=True):
        return s * 2.0
    jitted.__wrapped__.__module__ = "tests.dycore_gate.fake_jit"

    class Jit(_Toy):
        def step(self, s, dt):
            return jitted(s)
    with pytest.raises(RuntimeError, match="fix_mass"):
        run(Jit([2.0, 2.0]))

    class Static(_Toy):
        def step(self, s, dt):
            return self._advance(s, dt, True)

        @staticmethod
        def _advance(s, dt, fix_mass=False):
            return s * 2.0
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        run(Static([2.0, 2.0]))

    class CachedFlag(_Toy):
        def __init__(self, schedule):
            super().__init__(schedule)
            self._fix_mass = True

        def step(self, s, dt):
            return s * 2.0 if self._fix_mass else s
    with pytest.raises(RuntimeError, match="instance attribute _fix_mass"):
        run(CachedFlag([2.0, 2.0]))

    def make_advance(order):
        def advance(s, dt):
            return s * (1.0 + 0 * order) * 2.0
        advance.__module__ = "tests.dycore_gate.fake_fac"
        return advance

    def factory_core(order):
        class FromFactory(_Toy):
            def __init__(self, schedule):
                super().__init__(schedule)
                self._advance = make_advance(order)

            def step(self, s, dt):
                return self._advance(s, dt)
        return FromFactory([2.0, 2.0])
    assert run(factory_core(3), "T21").variant != \
        run(factory_core(5), "T21").variant


def test_guarded_fixer_call_needs_its_guard_off(monkeypatch):
    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp

    def close(s, fixer_on=False):
        return s

    def guarded(s, consv_te=0.0):
        if consv_te:
            s = close(s, fixer_on=True)
        return s * 2.0
    guarded.__module__ = "tests.dycore_gate.fake_guard"
    monkeypatch.setitem(cp._GUARDED_FIXER_CALLS,
                        f"tests.dycore_gate.fake_guard.{guarded.__qualname__}",
                        ("consv_te", "close", "planted"))

    def run(step):
        class Core(_Toy):
            pass
        Core.step = step
        Core.step.__module__ = "tests.dycore_gate.fake_guard"
        return cp.integrate("toy", model=Core([2.0, 2.0]), variant="",
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)

    def off(self, s, dt):
        return guarded(s)
    run(off)                                  # guard off: allowed

    def on(self, s, dt):
        return guarded(s, consv_te=1.0)
    with pytest.raises(RuntimeError, match="consv_te"):
        run(on)


def test_round20_planted_evasions(monkeypatch):
    import functools
    import types

    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp

    def run(model):
        return cp.integrate("toy", model=model, variant="",
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)

    # 1 an omitted config argument falls back to a fixer-ON default
    hot = types.SimpleNamespace(fix_mass=True)

    def tendencies(s, dt, config=hot):
        return s * 2.0
    tendencies.__module__ = "tests.dycore_gate.fake_omit"

    class Omits(_Toy):
        config = types.SimpleNamespace(fix_mass=False)

        def step(self, s, dt):
            return tendencies(s, dt)
    with pytest.raises(RuntimeError, match="omits config"):
        run(Omits([2.0, 2.0]))

    class Passes(Omits):
        def step(self, s, dt):
            return tendencies(s, dt, self.config)
    run(Passes([2.0, 2.0]))

    # 2 the guard bound by a constructor partial; exemption scoped to callee
    def close(s, fixer_on=False):
        return s

    def other(s, fixer_on=False):
        return s

    def guarded(s, consv_te=0.0):
        if consv_te:
            s = close(s, fixer_on=True)
        return s * 2.0
    guarded.__module__ = "tests.dycore_gate.fake_guard2"
    monkeypatch.setitem(cp._GUARDED_FIXER_CALLS,
                        f"tests.dycore_gate.fake_guard2.{guarded.__qualname__}",
                        ("consv_te", "close", "planted"))

    class BindsGuard(_Toy):
        def __init__(self, schedule):
            super().__init__(schedule)
            self._dyn = functools.partial(guarded, consv_te=1.0)

        def step(self, s, dt):
            return self._dyn(s)
    with pytest.raises(RuntimeError, match="binds consv_te"):
        run(BindsGuard([2.0, 2.0]))

    def guarded_plus(s, consv_te=0.0):
        if consv_te:
            s = close(s, fixer_on=True)
        return other(s, fixer_on=True) * 2.0     # NOT the reviewed call
    guarded_plus.__module__ = "tests.dycore_gate.fake_guard2"
    monkeypatch.setitem(
        cp._GUARDED_FIXER_CALLS,
        f"tests.dycore_gate.fake_guard2.{guarded_plus.__qualname__}",
        ("consv_te", "close", "planted"))

    class Extra(_Toy):
        def step(self, s, dt):
            return guarded_plus(s)
    with pytest.raises(RuntimeError, match=r"fixer_on=True \(to other\)"):
        run(Extra([2.0, 2.0]))

    # 3 a JAX scalar switch cached on the instance
    class JaxFlag(_Toy):
        def __init__(self, schedule):
            super().__init__(schedule)
            self._fix_mass = jnp.asarray(True)

        def step(self, s, dt):
            return s * 2.0
    with pytest.raises(RuntimeError, match="instance attribute _fix_mass"):
        run(JaxFlag([2.0, 2.0]))


class _HotConfig:
    """A project config class whose defaults turn a fixer on."""

    def __init__(self, fix_mass=True):
        self.fix_mass = fix_mass


def test_freshly_built_config_argument_is_scanned():
    import jax.numpy as jnp

    from scripts.matrix.conservation_probes import integrate

    def tendencies(s, dt, config=None):
        return s * 2.0

    def run(model):
        return integrate("toy", model=model, variant="",
                         state=jnp.ones(3, jnp.float64),
                         evolving=lambda s: (s,),
                         diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                         dt=1.0)

    class Builds(_Toy):
        config = _HotConfig(False)

        def step(self, s, dt):
            return tendencies(s, dt, config=_HotConfig())
    with pytest.raises(RuntimeError, match="builds config=_HotConfig"):
        run(Builds([2.0, 2.0]))

    class Forwards(Builds):
        def step(self, s, dt):
            return tendencies(s, dt, config=self.config)
    run(Forwards([2.0, 2.0]))


class _RemapConfig:
    def __init__(self, order=3):
        self.order = order


def test_round22_planted():
    import types

    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp
    from tests.dycore_gate.checks import check_probe_result

    def run(model, variant="T21"):
        return cp.integrate("toy", model=model, variant=variant,
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)

    # 2 a constructor default inside a call-site-built config is identity
    def remap(s, dt, config=None):
        return s * 2.0

    class Core(_Toy):
        def step(self, s, dt):
            return remap(s, dt, config=_RemapConfig())
    v3 = run(Core([2.0, 2.0])).variant
    _RemapConfig.__init__.__defaults__ = (5,)
    try:
        v5 = run(Core([2.0, 2.0])).variant
    finally:
        _RemapConfig.__init__.__defaults__ = (3,)
    assert v3 != v5

    # 3 a module-qualified fixer switch read as a branch condition
    options = types.ModuleType("tests.dycore_gate.fake_options")
    options.fix_mass = True

    class Branch(_Toy):
        def step(self, s, dt):
            return s * 2.0 if options.fix_mass else s
    with pytest.raises(RuntimeError, match="fix_mass"):
        run(Branch([2.0, 2.0]))

    # 1 a target budget is bound to its full measured identity
    r = run(_Toy([2.0, 2.0]), variant="")
    b = {"kind": "target", "mass_rel_max": 10.0, "energy_rel_max": 10.0,
         "energy_diagnostic": r.energy_diagnostic,
         "deck": {"n_steps": r.n_steps, "dt": r.dt, "mass0": r.mass0,
                  "energy0": list(r.energy0)},
         "measured": {"solver": r.solver, "variant": r.variant + "x"}}
    errs = check_probe_result(r, b, {}, {})
    assert any("target budget was reviewed for" in e for e in errs), errs


def test_round23_planted():
    import types

    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp

    # 1 a step_fn trampoline into a captured adapter object: the adapter's
    #   step is scanned (a fixer argument inside it fails the probe)
    def advance(s, dt, fix_mass=False):
        return s * 2.0

    class Adapter:
        def step(self, s, dt):
            return advance(s, dt, fix_mass=True)
    Adapter.step.__module__ = "tests.dycore_gate.fake_adapter"
    duo = Adapter()

    def step_fn(s, dt):
        return duo.step(s, dt)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        cp.integrate("toy", step_fn=step_fn, solver="tests.x.Y",
                     config={"k": 1}, variant="",
                     state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                     diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)

    # 2 a shared config passed by module reference
    options = types.ModuleType("tests.dycore_gate.fake_opts2")
    options.DEFAULT_CONFIG = _RemapConfig()

    def remap(s, dt, config=None):
        return s * 2.0

    class Shared(_Toy):
        def step(self, s, dt):
            return remap(s, dt, config=options.DEFAULT_CONFIG)

    def run():
        return cp.integrate("toy", model=Shared([2.0, 2.0]), variant="T21",
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)
    v3 = run().variant
    options.DEFAULT_CONFIG = _RemapConfig(5)         # scheme-only change
    assert run().variant != v3
    options.DEFAULT_CONFIG = _HotConfig()            # fixer ON
    with pytest.raises(RuntimeError, match="DEFAULT_CONFIG with fixers ON"):
        run()


def test_round24_planted():
    import types

    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp

    def remap(s, dt, config=None):
        return s * 2.0

    def model_run(model):
        return cp.integrate("toy", model=model, variant="T21",
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)

    # 1 shared dict / SimpleNamespace configs by module reference
    for make in (dict, types.SimpleNamespace):
        options = types.ModuleType("tests.dycore_gate.fake_opts3")
        options.DEFAULT_CONFIG = make(order=3)

        class Shared(_Toy):
            def step(self, s, dt):
                return remap(s, dt, config=options.DEFAULT_CONFIG)
        v3 = model_run(Shared([2.0, 2.0])).variant
        options.DEFAULT_CONFIG = make(order=5)
        assert model_run(Shared([2.0, 2.0])).variant != v3, make
        options.DEFAULT_CONFIG = make(fix_mass=True)
        with pytest.raises(RuntimeError, match="fixers ON"):
            model_run(Shared([2.0, 2.0]))

    # 2 the captured adapter is the receiver of what it reaches
    def advance(s, dt, fix_mass=False):
        return s * 2.0

    class Adapter:
        def step(self, s, dt):
            return self._advance(s, dt)

        def _advance(self, s, dt):
            return advance(s, dt, fix_mass=True)
    for n in ("step", "_advance"):
        getattr(Adapter, n).__module__ = "tests.dycore_gate.fake_adapter2"
    duo = Adapter()

    def step_fn(s, dt):
        return duo.step(s, dt)
    with pytest.raises(RuntimeError, match="call passes fix_mass=True"):
        cp.integrate("toy", step_fn=step_fn, solver="tests.x.Y",
                     config={"k": 1}, variant="",
                     state=jnp.ones(3, jnp.float64), evolving=lambda s: (s,),
                     diags=lambda s: (s.sum(), s.sum()), n_steps=2, dt=1.0)

    # 3 a constructor-cached scheme selector read by the step
    def cached(order):
        class Cached(_Toy):
            def __init__(self, schedule):
                super().__init__(schedule)
                self.remap_order = order

            def step(self, s, dt):
                return s * (2.0 + 0 * self.remap_order)
        return Cached([2.0, 2.0])
    assert model_run(cached(3)).variant != model_run(cached(5)).variant


def test_round25_planted():
    import jax.numpy as jnp

    from scripts.matrix import conservation_probes as cp

    def remap(s, dt, config=None):
        return s * 2.0

    def model_run(model):
        return cp.integrate("toy", model=model, variant="T21",
                            state=jnp.ones(3, jnp.float64),
                            evolving=lambda s: (s,),
                            diags=lambda s: (s.sum(), s.sum()), n_steps=2,
                            dt=1.0)

    # 1 a class-level shared config separate from self.config
    def with_remap(cfg):
        class Core(_Toy):
            remap_config = cfg

            def step(self, s, dt):
                return remap(s, dt, config=self.remap_config)
        return Core([2.0, 2.0])
    assert model_run(with_remap(_RemapConfig(3))).variant != \
        model_run(with_remap(_RemapConfig(5))).variant
    with pytest.raises(RuntimeError, match="fixers ON"):
        model_run(with_remap(_HotConfig()))

    # 2 two receivers of one method: each stage's selector is fingerprinted
    class Stage:
        def __init__(self, order):
            self.remap_order = order

        def step(self, s, dt):
            return s * (1.0 + 0 * self.remap_order)
    Stage.step.__module__ = "tests.dycore_gate.fake_stage"

    def split(pre_order, post_order):
        import types
        pre, post = Stage(pre_order), Stage(post_order)
        mod = types.ModuleType("tests.fake_split")

        def core(s, dt):
            return post.step(pre.step(s, dt), dt) * 2.0
        core.__module__, core.__qualname__ = "tests.fake_split", "core"
        mod.core = core
        with cp.count_calls(mod, "core") as calls:
            return cp.integrate("toy", step_fn=lambda s, dt: mod.core(s, dt),
                                solver="tests.fake_split.core", calls=calls,
                                config={"k": 1}, variant="",
                                state=jnp.ones(3, jnp.float64),
                                evolving=lambda s: (s,),
                                diags=lambda s: (s.sum(), s.sum()),
                                n_steps=2, dt=1.0).variant
    base = split(3, 3)
    assert split(5, 3) != base
    assert split(3, 5) != base


@pytest.mark.parametrize("wrapped", [False, True])
def test_reachable_defaults_do_not_depend_on_global_order(monkeypatch, wrapped,
                                                         tmp_path):
    """A deep first encounter must not hide a shallow callee's fixer."""
    import functools
    import inspect
    from types import SimpleNamespace

    from scripts.matrix import conservation_probes as cp

    # Real bytecode/global references, with a direct and a depth-four path.
    ns = {"__name__": "tests.dycore_gate.reach_fixture"}
    source = """
def leaf3(fix_mass=True): pass
def leaf2(): return leaf3()
def leaf1(): return leaf2()
def shared(): return leaf1()
def chain3(): return shared()
def chain2(): return chain3()
def chain1(): return chain2()
def root(): return direct(), chain1()
"""
    path = tmp_path / "reachable.py"
    path.write_text(source)
    exec(compile(source, str(path), "exec", dont_inherit=True), ns)
    direct = ns["shared"]
    if wrapped:
        direct = functools.partial(direct)
        # Non-function JIT-style unwraps consume no delegate depth.
        for _ in range(4):
            direct = SimpleNamespace(__wrapped__=direct)
    ns["direct"] = direct
    original = inspect.getclosurevars
    records = []
    for reverse in (False, True):
        def ordered(fn):
            cv = original(fn)
            return cv._replace(globals=dict(sorted(cv.globals.items(),
                                                    reverse=reverse)))
        monkeypatch.setattr(cp.inspect, "getclosurevars", ordered)
        reach = cp.reachable_functions(ns["root"])
        assert ns["leaf3"] in reach  # at minimum depth four, not six/seven
        assert any("fix_mass" in f for f in cp._delegate_fixers(ns["leaf3"]))
        records.append(cp._defaults_fingerprint(reach))
        assert len({id(f) for f in reach}) == len(reach)
    assert records[0] == records[1]


@pytest.mark.parametrize("partial", [False, True])
def test_reachable_function_cap_is_closed_and_duplicates_are_allowed(monkeypatch,
                                                                     partial, tmp_path):
    import functools

    from scripts.matrix import conservation_probes as cp

    ns = {"__name__": "tests.dycore_gate.reach_cap"}
    path = tmp_path / "cap.py"
    path.write_text("def leaf(): pass\ndef root(): return first(), second()")
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), ns)
    ns["first"] = ns["second"] = (functools.partial(ns["leaf"])
                                    if partial else ns["leaf"])
    # Exactly the existing cap, including duplicate references, is admitted.
    count = 3 if partial else 2
    monkeypatch.setattr(cp, "REACH_MAX_FUNCTIONS", count)
    assert len(cp.reachable_functions(ns["root"])) == count
    monkeypatch.setattr(cp, "REACH_MAX_FUNCTIONS", count - 1)
    with pytest.raises(RuntimeError, match="reachable function scan exceeds"):
        cp.reachable_functions(ns["root"])


def test_reachable_default_400_function_boundary(tmp_path):
    from scripts.matrix import conservation_probes as cp

    assert cp.REACH_MAX_FUNCTIONS == 400
    ns = {"__name__": "tests.dycore_gate.reach_400"}
    functions = "\n".join(f"def f{i}(): pass" for i in range(400))
    for n in (399, 400):
        calls = ",".join(f"f{i}()" for i in range(n))
        path = tmp_path / f"cap{n}.py"
        path.write_text(functions + f"\ndef root(): return ({calls})")
        exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), ns)
        if n == 399:
            assert len(cp.reachable_functions(ns["root"])) == 400
        else:
            with pytest.raises(RuntimeError, match="scan exceeds 400"):
                cp.reachable_functions(ns["root"])


def test_source_literals_ignore_docs_annotations_and_compiler_folding(tmp_path):
    from scripts.matrix import conservation_probes as cp

    records = []
    for i, (doc, annotation) in enumerate((
            ("first doc", "'annotation A'"),
            ("different doc", "'annotation B'"))):
        source = (f"def core(x: {annotation}) -> {annotation}:\n"
                  f"    {doc!r}\n"
                  f"    local: {annotation} = 3\n"
                  "    def nested():\n"
                  f"        {doc!r}\n"
                  "        return 2 * 5\n"
                  "    return local + nested()\n")
        path = tmp_path / f"literals{i}.py"
        path.write_text(source)
        ns = {"__name__": "tests.dycore_gate.literal_fixture"}
        exec(compile(source, str(path), "exec", dont_inherit=True), ns)
        records.append(cp._defaults_fingerprint([ns["core"]]))
    assert records[0] == records[1]
    # The compiler folds 2*5 to 10; the source fingerprint keeps BOTH sites.
    assert "'literal', 'int', '2'" in repr(records[0])
    assert "'literal', 'int', '5'" in repr(records[0])
    changed = source.replace("2 * 5", "2 * 7")
    path = tmp_path / "changed.py"
    path.write_text(changed)
    exec(compile(changed, str(path), "exec", dont_inherit=True), ns)
    assert cp._defaults_fingerprint([ns["core"]]) != records[0]


def test_source_literals_refuse_unavailable_source():
    from scripts.matrix import conservation_probes as cp

    ns = {"__name__": "tests.dycore_gate.unavailable"}
    exec("def core(): return 3", ns)
    with pytest.raises((ValueError, RuntimeError), match="source"):
        cp._defaults_fingerprint([ns["core"]])


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_digest_roundoff_and_real_relative_change(scale):
    import numpy as np

    from scripts.matrix.conservation_probes import config_digest

    a = scale * np.array([0.0, -0.123456789, 0.75, 1.23456789])
    base = config_digest(a)
    assert config_digest(np.array([1., 1e-10])) == config_digest(np.array([1., 2e-10]))
    assert config_digest(np.nextafter(a, np.inf)) == base
    b = a.copy()
    b[1] += 1e-6 * np.max(np.abs(a))
    assert config_digest(b) != base
    assert config_digest(a * (1 + 1e-6)) != base
    assert config_digest(np.array([0.5], dtype=np.float32)) != config_digest(
        np.array([0.5], dtype=np.float64))
    assert config_digest(a.reshape(2, 2)) != base
    assert config_digest(float(a[-1])) == config_digest(
        float(np.nextafter(a[-1], np.inf)))
    assert config_digest(float(a[-1]) * (1 + 1e-6)) != config_digest(
        float(a[-1]))


def test_digest_decade_zero_nonfinite_and_exact_integer_controls():
    import numpy as np

    from scripts.matrix.conservation_probes import config_digest

    assert config_digest(np.array([1.0, -0.5])) == config_digest(
        np.array([np.nextafter(1.0, 0), -0.5]))
    assert config_digest(np.array([0.0])) == config_digest(np.array([-0.0]))
    assert config_digest(np.array([], dtype=float)) != config_digest(
        np.zeros(1))
    tiny = np.nextafter(0.0, 1.0)
    assert config_digest(np.array([tiny])) != config_digest(np.array([0.0]))
    assert config_digest(np.array([1, 2])) != config_digest(np.array([1, 3]))
    for v in (np.nan, np.inf, -np.inf):
        assert config_digest({"nonfinite": v, "order": 3}) != config_digest(
            {"nonfinite": v, "order": 5})
        assert config_digest(np.array([v, 3.0])) != config_digest(
            np.array([v, 5.0]))
        assert config_digest(np.array([v, 1.23456789])) == config_digest(
            np.array([v, np.nextafter(1.23456789, np.inf)]))
        assert config_digest(np.array([v, 3.0])) != config_digest(
            np.array([3.0, v]))


def test_pe_latlon_energy_includes_lid_work_with_sign_and_amplitude_controls(
        monkeypatch):
    from scripts.matrix import conservation_probes as cp

    matrix = cp._matrix()
    original = matrix._latlon_as83_lid_step_work_fn
    monkeypatch.setattr(matrix, "_latlon_as83_lid_step_work_fn", lambda *a: None)
    assert cp.run_probe("pe_latlon").status == "ERROR"
    results = []
    for factor in (1.0, 0.5, -1.0):
        def scaled(grid, sigma, config):
            work = original(grid, sigma, config)
            assert work is not None
            return lambda before, after: factor * work(before, after)
        monkeypatch.setattr(matrix, "_latlon_as83_lid_step_work_fn", scaled)
        r = cp.run_probe("pe_latlon")
        assert r.status == "OK", r.notes
        results.append(r)
    full, half, wrong = results
    limit = BUDGETS["pe_latlon"]["energy_rel_max"]
    assert full.energy_rel_max <= limit
    assert half.energy_rel_max > limit
    assert wrong.energy_rel_max > limit
    assert full.energy_work_end != 0
    assert half.energy_work_end == 0.5 * full.energy_work_end
    assert wrong.energy_work_end == -full.energy_work_end
    assert full.mass_rel_max == half.mass_rel_max == wrong.mass_rel_max
    assert (full.energy_raw_rel_max == half.energy_raw_rel_max ==
            wrong.energy_raw_rel_max)


def test_fingerprint_source_names_without_compiler_tables(monkeypatch, tmp_path):
    from scripts.matrix import conservation_probes as cp
    path = tmp_path / "reads.py"
    path.write_text("def core(x: annotation): return scale + x\n")
    ns = {"annotation": int, "scale": 3}
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), ns)
    monkeypatch.setattr(cp.inspect, "getclosurevars", lambda f: pytest.fail("compiler names"))
    before = cp._defaults_fingerprint([ns["core"]])
    ns["annotation"] = float
    assert cp._defaults_fingerprint([ns["core"]]) == before
    ns["scale"] = 5
    assert cp._defaults_fingerprint([ns["core"]]) != before
    assert cp._canonical(cp._PUBLIC_JAX_ARRAY) == ("public class", "jax.Array")
    import numpy as np
    from legoesm.grids.icon_grid import ICONGrid
    grid = ICONGrid._make([None] * len(ICONGrid._fields))._replace(
        pos_on_tplane_e_x=np.ones(2), pos_on_tplane_e_y=np.zeros(2))
    assert cp.config_digest(grid) == cp.config_digest(grid._replace(
        pos_on_tplane_e_y=np.full(2, 1e-16)))
    assert cp.config_digest(grid) != cp.config_digest(grid._replace(
        pos_on_tplane_e_y=np.full(2, 1e-6)))


@pytest.mark.parametrize("level", [3, 4])
def test_pinned_mesh_tracks_production_without_building_on_load(level, monkeypatch):
    import numpy as np
    from legoesm.grids import voronoi
    from scripts.matrix import conservation_probes as cp
    from legoesm.core.precision import PrecisionPolicy, set_policy, get_policy
    old = get_policy()
    try:
        set_policy(PrecisionPolicy.fp64())
        monkeypatch.setenv("LEGOESM_MESH_CACHE_DISABLE", "1")
        fresh = voronoi.create_voronoi_mesh(level)
        monkeypatch.setattr(voronoi, "create_voronoi_mesh", lambda *a, **k: pytest.fail("build on load"))
        pinned = cp.probe_mesh(level)
        assert pinned.areaCell.dtype == np.float64
        assert np.max(np.abs(pinned.areaCell - fresh.areaCell)) <= .01 * np.max(fresh.areaCell)
    finally:
        set_policy(old)


def test_portability_capture_records_raw_arrays_and_restores_instrumentation(
        monkeypatch):
    import numpy as np

    from scripts.matrix import conservation_probes as cp
    from scripts.validate.dycore.capture_portability import capture

    a = np.array([1.234567890123, -0.5])
    original = (cp._canonical, cp.config_digest, cp._defaults_fingerprint,
                cp.integrate)
    def toy():
        cp.config_digest(a)
        return _toy_run([2.0, 2.0])
    monkeypatch.setitem(cp.PROBES, "toy", toy)
    records, arrays = capture(cp, ["toy"])
    assert records["toy"]["result"]["status"] == "OK"
    assert records["toy"]["digests"] and records["toy"]["defaults"]
    assert len(records["toy"]["states"]) == 5
    first, last = records["toy"]["states"][0], records["toy"]["states"][-1]
    assert first.keys() == last.keys() and first != last
    assert arrays and all(np.array_equal(v, a) for v in arrays.values())
    assert all(not np.shares_memory(v, a) for v in arrays.values())
    assert original == (cp._canonical, cp.config_digest, cp._defaults_fingerprint,
                        cp.integrate)
    def fail(name):
        raise RuntimeError("planted capture failure")
    monkeypatch.setattr(cp, "run_probe", fail)
    with pytest.raises(RuntimeError, match="planted capture"):
        capture(cp, ["toy"])
    assert original == (cp._canonical, cp.config_digest, cp._defaults_fingerprint,
                        cp.integrate)


def test_source_tree_operators_fstrings_names_and_stale_source(tmp_path):
    from scripts.matrix import conservation_probes as cp

    count = 0
    def load(source):
        nonlocal count
        count += 1
        path = tmp_path / f"tree{count}.py"
        path.write_text(source)
        ns = {"__name__": "tests.dycore_gate.source_tree"}
        exec(compile(source, str(path), "exec", dont_inherit=True), ns)
        return ns["core"], path

    def record(source):
        fn, _ = load(source)
        return cp._defaults_fingerprint([fn])

    for left, right in (("a-b+c", "a+b-c"), ("a*b+c", "a+b*c"),
                        ("a<b<=c", "a<=b<c"), ("-2", "+2")):
        assert record(f"def core(a,b,c): return {left}\n") != record(
            f"def core(a,b,c): return {right}\n")
    assert record('def core(x): return f"left {x * 2:.3f} right"\n') == record(
        'def core(x):\n    return (\n        f"left {x*2:.3f} right"\n    )\n')
    assert record("def core(x):\n    local = 3\n    return x * local\n") != record(
        "def core(x):\n    renamed = 3\n    return x * renamed\n")
    assert record("FOO=3\nBAR=5\ndef core(x): return x * FOO\n") != record(
        "FOO=3\nBAR=5\ndef core(x): return x * BAR\n")
    fn, path = load("def core(a,b,c): return a-b+c\n")
    cp._defaults_fingerprint([fn])
    path.write_text("def core(a,b,c): return a+b-c\n")
    with pytest.raises(ValueError, match="source stale"):
        cp._defaults_fingerprint([fn])


def test_nonfinite_default_does_not_hide_a_selector():
    from scripts.matrix import conservation_probes as cp

    def core(config={"ceiling": float("inf"), "order": 3}):
        return config
    before = cp._defaults_fingerprint([core])
    core.__defaults__ = ({"ceiling": float("inf"), "order": 5},)
    assert cp._defaults_fingerprint([core]) != before


def test_raw_and_residual_energy_are_bounded_independently():
    budget = {**BUDGETS["pe_latlon"], "energy_raw_rel_max": 1.8e-10}
    good = _ok(energy_raw_rel_max=0.5 * budget["energy_raw_rel_max"])
    assert not check_probe_result(good, budget, REGISTRY, FROZEN_LEGACY)
    assert any("raw energy" in msg for msg in check_probe_result(
        dataclasses.replace(good, energy_raw_rel_max=2 * budget["energy_raw_rel_max"]),
        budget, REGISTRY, FROZEN_LEGACY))
    assert any("max energy" in msg for msg in check_probe_result(
        dataclasses.replace(good, energy_rel_max=2 * budget["energy_rel_max"]),
        budget, REGISTRY, FROZEN_LEGACY))
