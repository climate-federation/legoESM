"""Direct checks for the CPU timing instruments, without compiling CAM6."""
import jax.numpy as jnp
import pytest

from scripts.bench.profile_wb_classical import measure, stage_spec
from scripts.bench.bench_speedy_vs_spectral import build_case


def test_production_curriculum_stage_selection():
    deck = dict(n_epochs=4, loss=dict(train_leads_hours=[6, 12, 24, 72],
                                     train_curriculum_hours=[6, 12, 24, 72]))
    assert stage_spec(deck, 1) == ((6, 12, 24, 72), 1)
    assert stage_spec(deck, 4) == ((6, 12, 24, 72), 4)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="stage"):
            stage_spec(deck, bad)
    deck["n_epochs"] = 3
    with pytest.raises(ValueError, match="equal"):
        stage_spec(deck, 1)


def test_measure_executes_each_repeat_and_returns_last_tree():
    calls = []

    def call(x):
        calls.append(len(calls) + 1)
        return {"result": x * calls[-1]}

    elapsed, result = measure(call, (jnp.array(2.0),), 3)
    assert calls == [1, 2, 3]
    assert len(elapsed) == 3 and all(t >= 0 for t in elapsed)
    assert float(result["result"]) == 6.0


def test_dycore_case_has_common_levels_constants_and_nonrest_input():
    from legoesm import constants
    case = build_case(3, 4, 600.0)
    grid, sigma, state, carry = case[:4]
    spectral_cfg, speedy_cfg = case[-2:]
    assert sigma.n_levels == 4
    assert grid.n_max == 3
    assert float(jnp.abs(state.T_hat.data[3]).max()) > 0
    assert carry.prev is state and carry.curr is state
    assert spectral_cfg.g == speedy_cfg.grav == constants.g
    assert speedy_cfg.rgas == constants.R_d
    assert speedy_cfg.akap == constants.kappa
    assert not state.tracers
    assert spectral_cfg.si_substeps == 3
