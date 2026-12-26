"""Swapping the dycore: one deck, one driver, only the names that pick the
core change -- and every core runs in the precision the deck asks for.

``ModelDriver(deck).setup()`` builds the core and its initial state; the core's
own ``step(state, dt)`` is then called twice.  A core the driver cannot run is
refused in ``setup()`` with a message that says what to do instead (it never
fails inside the first step).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.dycore_gate.registry import DRIVER_ROWS, EXEMPT, REGISTRY
from tests.dycore_gate.test_factory_products import deck_config, product_failures
from tests.dycore_gate.test_moist_buoyancy import DRIVER_SETUP_REFUSED

#: every physics-based 3-D core (the driver refuses the shallow-water rows;
#: learned emulators have no precision contract)
ROWS = sorted(r for r, (key, _) in DRIVER_ROWS.items()
              if r[0] != "shallow_water" and REGISTRY[key].status != EXEMPT)

#: fp32 runs: the fields a core keeps in fp64 on purpose, so that the mass
#: budget does not round
FP64_IN_FP32 = {
    ("hydrostatic", "finite_volume", "latlon"): {".p_s.data"},
    ("hydrostatic", "centered", "latlon"): {".p_s.data"},
    ("hydrostatic", "latlon_cgrid", "latlon"): {".p_s.data"},
}


def _leaves(state):
    return {jax.tree_util.keystr(p): x for p, x in
            jax.tree_util.tree_leaves_with_path(state)
            if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)}


def _wide(state):
    return {k for k, x in _leaves(state).items()
            if x.dtype in (jnp.float64, jnp.complex128)}


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("row", ROWS, ids="-".join)
def test_driver_runs_the_core_the_deck_names(row, precision, tmp_path, request):
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver

    prev = get_policy()                 # setup() installs the deck's policy
    request.addfinalizer(lambda: set_policy(prev))
    d = ModelDriver(deck_config(row)._replace(precision=precision),
                    output_dir=str(tmp_path))
    if row in DRIVER_SETUP_REFUSED:
        refused = DRIVER_SETUP_REFUSED[row]
        with pytest.raises(refused[0], match=refused[1]):
            d.setup()
        return
    d.setup()
    core = d.model
    assert not product_failures(row, core)
    state = d._fv3_duo_fresh_ic() if row[1] == "fv3_duo" else d.state
    first = _leaves(state)
    want = (set(first) if precision == "fp64"
            else FP64_IN_FP32.get(row, set()))
    assert _wide(state) == want, "initial state"
    for k in (1, 2):
        state = type(core).step(core, state, float(d.config.dycore.dt))
        got = _leaves(state)
        bad = [n for n, x in got.items() if not np.all(np.isfinite(x))]
        assert not bad, f"non-finite {bad} after step {k}"
        assert _wide(state) & set(first) == want, f"after step {k}"


def test_decks_differ_only_in_the_core():
    """The shared deck is ONE configuration: apart from the names (and the
    grid size, a number of a different meaning on each grid) only the cores
    with a fixed grid or without a mass fixer need their own values."""
    ref = deck_config(("hydrostatic", "mpas", "mpas"))
    own = {"speedy": {"grid.nlev", "grid.vertical_coord", "dycore.dt",
                      "dycore.fix_mass"},
           "icon": {"dycore.fix_mass"}}
    names = {"grid.grid_type", "grid.resolution", "dycore.model_type",
             "dycore.discretization"}
    for row in ROWS:
        cfg = deck_config(row)
        diff = {f for f in cfg._fields if getattr(cfg, f) != getattr(ref, f)}
        assert diff <= {"grid", "dycore"}, (row, diff)
        sub = {f"{part}.{f}" for part in ("grid", "dycore")
               for f in getattr(cfg, part)._fields
               if getattr(getattr(cfg, part), f) != getattr(getattr(ref, part), f)}
        assert sub <= names | own.get(row[1], set()), (row, sub)
