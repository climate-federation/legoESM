from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
import textwrap

import numpy as np

SCRIPT = (
    Path(__file__).parents[3]
    / "scripts/validate/ocean_fidelity/testcases/"
    "nemo_testcase_l2_gyre_round72_tracer_stage.py"
)
SPEC = importlib.util.spec_from_file_location("round72_tracer_stage", SCRIPT)
assert SPEC and SPEC.loader
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def _fields() -> dict[str, np.ndarray]:
    shape = (3, 2, 2)
    kbb = np.arange(np.prod(shape), dtype=np.float64).reshape(shape, order="F")
    rhs = np.full(shape, 0.25, dtype=np.float64)
    kaa = kbb + np.float64(2.0) * rhs
    return {
        "r3t_Kbb": np.zeros(shape[:2], dtype=np.float64),
        "r3t_Kmm": np.zeros(shape[:2], dtype=np.float64),
        "r3t_Kaa": np.zeros(shape[:2], dtype=np.float64),
        "Kbb_T": kbb,
        "after_sbc_T": rhs,
        "Kaa_T": kaa,
    }


def test_replay_update_matches_written_association_and_plant_fires() -> None:
    wet = np.ones((2, 3, 2), dtype=bool)
    replay, expected = GATE.replay_update(
        _fields(), "T", np.float64(2.0), wet)
    np.testing.assert_array_equal(replay, expected)

    replay, planted = GATE.replay_update(
        _fields(), "T", np.float64(2.0), wet, plant_kaa_ulp=True)
    assert np.count_nonzero(replay != planted) == 1


def test_stage2_transport_hook_is_default_inert() -> None:
    hooks = GATE.model_module._NEMOWSRK3TestHooks()
    assert hooks.stage2_tracer_transport_override is None
    target = tuple(np.ones((1, 1, 1), dtype=np.float64) for _ in range(3))
    assert hooks._replace(
        stage2_tracer_transport_override=target
    ).stage2_tracer_transport_override is target


def test_production_cen2_call_fits_the_model_function(monkeypatch) -> None:
    sentinel = object()
    signature = inspect.signature(GATE.model_module._nemo_cen2_tracer_rhs)

    def fake_cen2(*args, **kwargs):
        signature.bind(*args, **kwargs)
        assert args == tuple(range(7))
        return sentinel

    monkeypatch.setattr(
        GATE.model_module, "_nemo_cen2_tracer_rhs", fake_cen2
    )
    assert GATE._certified_cen2_rhs(*range(7)) is sentinel


def test_live_stage_rows_routes_direct_cen2_call_through_certified_wrapper():
    """Plant the round-72 direct caller, not only the wrapper it should use."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(GATE._live_stage_rows)))
    calls = [
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("_certified_cen2_rhs") == 1
    assert "_nemo_cen2_tracer_rhs" not in calls
