"""Direct checks for the CPU timing instruments, without compiling CAM6."""
import jax.numpy as jnp
import pytest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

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


def test_thin_deck_only_changes_sampling_epoch_budget_and_validation_enable():
    root = Path(__file__).resolve().parents[2]
    decks = root / "config/wb/campaign"
    old = yaml.safe_load((decks / "spectral_t63_cam6_tier3_v9.yaml").read_text())
    thin = yaml.safe_load((decks / "spectral_t63_cam6_tier3_v10_thin_proposal.yaml").read_text())
    diff = {k for k in old.keys() | thin.keys() if old.get(k) != thin.get(k)}
    assert diff == {"train_windows", "n_epochs", "n_val_windows"}
    assert thin["n_epochs"] == 12 and thin["n_val_windows"] == 24
    windows = thin["train_windows"]
    assert len(windows) == 60 and len({tuple(w) for w in windows}) == 60
    for year in range(2015, 2020):
        expected = [(year, int((np.datetime64(f"{year}-{m:02}-01") -
                               np.datetime64(f"{year}-01-01")) /
                              np.timedelta64(1, "D")), 1)
                    for m in range(1, 13)]
        assert [tuple(w) for w in windows if w[0] == year] == expected
    # Actual production indexing, no ERA5 download or duplicated calendar logic.
    from legoesm.training import scale_build as sb
    cfg = SimpleNamespace(training_core="spectral", smoke=False)
    times = np.arange(np.datetime64("2015-01-01T00"),
                      np.datetime64("2021-01-01T00"), np.timedelta64(6, "h"))
    _, stride, _ = sb.wb_lead_strides(cfg, thin, 6)
    idx = list(sb._training_sample_indices(cfg, thin, times, 4, stride))
    old_idx = list(sb._training_sample_indices(cfg, old, times, 4, stride))
    assert len(idx) == 240
    assert len(old_idx) == 7292  # Last 12 ICs target the held-out 2020 year.
    assert all(str(times[tg])[:4] != "2020" for _, _, tg in idx)
    assert stage_spec(thin, 4)[1] == 4
