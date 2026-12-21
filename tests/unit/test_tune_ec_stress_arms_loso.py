"""Exercise the LOSO CLI and verdict with synthetic artifacts and no drivers."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import pytest


SITES = ["US-SRM", "US-Whs", "US-Ton", "US-Var", "FR-Pue"]
ARMS = ("beta_theta", "phydro")


@pytest.fixture(scope="module")
def tuner():
    path = Path(__file__).resolve().parents[2] / "scripts/run/tune_ec_stress_arms.py"
    spec = importlib.util.spec_from_file_location("tune_ec_stress_arms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def split(tuner, tmp_path, monkeypatch):
    monkeypatch.setattr(tuner, "OUT_DIR", tmp_path)
    monkeypatch.setattr(tuner, "SPLIT_JSON", tmp_path / "split.json")
    split = {site: {"train": [0, 1], "test": list(range(2, 8)) if i == 0 else [2]}
             for i, site in enumerate(SITES)}
    _write_json(tuner.SPLIT_JSON, split)
    return split


@pytest.mark.parametrize("site", SITES)
def test_training_site_resolution(tuner, site):
    args = argparse.Namespace(holdout_site=site, sites=None, init_id=0, evaluate=False)
    assert tuner._resolve_sites(argparse.ArgumentParser(), args) == [
        s for s in SITES if s != site
    ]


@pytest.mark.parametrize(("extra_args", "error"), [
    (["--sites", *SITES], "--sites cannot be combined"),
    (["--init-id", "-1", "--evaluate"], "requires --init-id 0, 1 or 2"),
    (["--init-id", "3"], "requires --init-id 0, 1 or 2"),
])
def test_invalid_fold_options(tuner, monkeypatch, capsys, extra_args, error):
    monkeypatch.setattr(sys, "argv", ["tuner", "--holdout-site", SITES[0], *extra_args])
    with pytest.raises(SystemExit) as exc:
        tuner.main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_result_paths(tuner, tmp_path, monkeypatch):
    monkeypatch.setattr(tuner, "OUT_DIR", tmp_path)
    assert Path(tuner._result_path("phydro", 2)) == tmp_path / "phydro_init2.json"
    assert Path(tuner._result_path("beta_theta", -1, "_test")) == (
        tmp_path / "beta_theta_default_test.json"
    )
    fold = tmp_path / "loso" / "US-SRM"
    assert Path(tuner._result_path("phydro", 2, holdout_site="US-SRM")) == (
        fold / "phydro_init2.json"
    )
    assert Path(tuner._result_path("phydro", 2, "_test", holdout_site="US-SRM")) == (
        fold / "phydro_init2_test.json"
    )


def test_evaluate_held_out_years(tuner, split, tmp_path, monkeypatch):
    site, arm = "US-SRM", "beta_theta"
    fold = tmp_path / "loso" / site
    _write_json(fold / "beta_theta_init2.json",
                {"status": "ok", "raw": {"param": 7},
                 "eval_history": [{"finite": True, "loss": 3}]})
    built, forwards = [], []

    def build_site(s, a, years):
        built.append((s, a, years))
        return years[0]

    def loss_for_year(year, a):
        def loss(raw):
            forwards.append((year, a, raw))
            return year + raw["param"]
        return loss

    monkeypatch.setattr(tuner, "build_site", build_site)
    monkeypatch.setattr(tuner, "site_loss_fn", loss_for_year)
    monkeypatch.setattr(tuner.jax, "jit", lambda f: f)
    monkeypatch.setattr(tuner, "constrain", lambda raw, _arm: raw)
    monkeypatch.setattr(sys, "argv", ["tuner", "--holdout-site", site, "--arm", arm,
                                      "--init-id", "2", "--evaluate"])
    assert tuner.main() == 0
    years = split[site]["test"]
    assert built == [(site, arm, [year]) for year in years]
    assert forwards == [(year, arm, {"param": 7}) for year in years]
    result = json.loads((fold / "beta_theta_init2_test.json").read_text())
    assert result["test_loss"] == {site: {str(year): year + 7 for year in years}}
    assert result["train_loss"] == 3


def _tuning_artifact(arm, seed, loss):
    return {"arm": arm, "init_id": seed, "status": "ok",
            "eval_history": [{"loss": loss + 1, "finite": True},
                             {"loss": loss, "finite": True},
                             {"loss": None, "finite": False}]}


@pytest.fixture
def folds(split, tmp_path):
    def write(b_losses, *, missing_site=None, penalised=False):
        for i, (site, b_loss) in enumerate(zip(SITES, b_losses, strict=True)):
            if site == missing_site:
                continue
            path = tmp_path / "loso" / site
            years = split[site]["test"]
            for arm, seed, loss in zip(ARMS, (i % 3, (i + 1) % 3), (10, b_loss)):
                for init in range(3):
                    _write_json(path / f"{arm}_init{init}.json",
                                _tuning_artifact(arm, init, 0.2 if init == seed else 0.3))
                    test = dict.fromkeys(years, loss if init == seed else 0.1)
                    if penalised and i == 0 and arm == "phydro" and init == seed:
                        test[years[0]] = None
                    _write_json(path / f"{arm}_init{init}_test.json",
                                {"arm": arm, "init_id": init, "train_loss": 9,
                                 "test_loss": {site: test}})
    return write


@pytest.mark.parametrize(("b_losses", "winner", "median", "signs"), [
    ([8, 8, 8, 8, 12], "P-hydro WINS", "+0.2000", "B better=4 A better=1"),
    ([12, 12, 12, 12, 8], "beta_theta WINS", "-0.2000", "B better=1 A better=4"),
])
def test_loso_winner(tuner, folds, capsys, b_losses, winner, median, signs):
    folds(b_losses)
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert f"LOSO VERDICT: {winner}" in out
    assert f"LOSO HEADLINE median (A-B)/A = {median} over 10 site-years" in out
    assert signs in out
    for i, (site, loss) in enumerate(zip(SITES, b_losses, strict=True)):
        assert f"{site} selected seeds A={i % 3} B={(i + 1) % 3}" in out
        assert f"{site} median (A-B)/A = {(10 - loss) / 10:+.4f}" in out


@pytest.mark.parametrize("b_losses", [
    [8, 8, 8, 12, 12],                 # Clears margin, only three site signs.
    [9.5, 9.5, 9.5, 9.5, 9.5],       # Exactly on the strict margin.
])
def test_loso_no_demonstrated_advantage(tuner, folds, capsys, b_losses):
    folds(b_losses)
    tuner.loso_verdict()
    assert "LOSO VERDICT: no demonstrated advantage" in capsys.readouterr().out


def test_loso_pools_years_before_headline_median(tuner, folds, capsys):
    folds([8, 9.8, 9.8, 9.8, 9.8])
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO HEADLINE median (A-B)/A = +0.2000 over 10 site-years" in out
    assert "LOSO VERDICT: P-hydro WINS" in out


def test_loso_missing_fold(tuner, folds, capsys):
    folds([8] * 5, missing_site="FR-Pue")
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO VERDICT: INCOMPLETE" in out
    assert "FR-Pue selected seeds A=None B=None" in out
    assert "LOSO HEADLINE" not in out


def test_loso_missing_best_train_test(tuner, folds, tmp_path, capsys):
    folds([8] * 5)
    (tmp_path / "loso/US-SRM/phydro_init1_test.json").unlink()
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO VERDICT: INCOMPLETE — US-SRM phydro: best-train seed 1" in out
    assert "LOSO HEADLINE" not in out


def test_loso_missing_test_year(tuner, folds, tmp_path, capsys):
    folds([8] * 5)
    path = tmp_path / "loso/US-SRM/phydro_init1_test.json"
    artifact = json.loads(path.read_text())
    del artifact["test_loss"]["US-SRM"]["2"]
    _write_json(path, artifact)
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO VERDICT: INCOMPLETE — US-SRM: selected seeds must cover" in out
    assert "LOSO HEADLINE" not in out


def test_loso_wrong_seed_test_artifact(tuner, folds, tmp_path, capsys):
    folds([8] * 5)
    fold = tmp_path / "loso/US-SRM"
    (fold / "phydro_init1_test.json").write_bytes(
        (fold / "phydro_init2_test.json").read_bytes()
    )
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO VERDICT: INCOMPLETE — US-SRM phydro: test artifact does not match seed 1" in out
    assert "LOSO HEADLINE" not in out


def test_loso_penalised_year(tuner, folds, capsys):
    folds([8] * 5, penalised=True)
    tuner.loso_verdict()
    out = capsys.readouterr().out
    assert "LOSO VERDICT: WITHHELD — 1 paired site-years penalised" in out
    assert "LOSO HEADLINE" not in out
    assert "WINS" not in out


def test_loso_original_reference(tuner, folds, tmp_path, capsys, monkeypatch):
    folds([8] * 5)
    _write_json(tmp_path / "beta_theta_init5.json", _tuning_artifact("beta_theta", 5, 0.1))
    path = tmp_path / "beta_theta_init5_test.json"
    _write_json(path, {"test_loss": {"US-SRM": {"2": 2, "3": 4}, "FR-Pue": {"2": 9}}})
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["tuner", "--loso-verdict"])
    assert tuner.main() == 0
    out = capsys.readouterr().out
    assert "US-SRM original in-sample-site beta_theta init5 mean test loss=3.00000" in out
    assert "FR-Pue original in-sample-site beta_theta init5 mean test loss=9.00000" in out
    assert "LOSO VERDICT: P-hydro WINS" in out
    assert path.read_bytes() == before
