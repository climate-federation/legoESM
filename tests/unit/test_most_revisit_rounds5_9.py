"""MOST revisit rounds 5-9 analysis scripts: every module imports, and one known-answer check per module."""
import importlib
import os
import pathlib
import sys

import numpy as np
import pytest
import xarray as xr

HERE = (pathlib.Path(__file__).parents[2] / "scripts/validate/most_revisit").resolve()
CAMPAIGN_ROOT = "/work/bb1596/b309178/diffESM/most_revisit"

MODULES = ("groups", "local_scaling", "zi_exp_score", "windfix", "windfix_loso", "windfix_compare",
           "sensor_audit", "r7", "dyercheck_probe")


class _Mods(dict):
    """Import on first use; only the tests of a module whose campaign inputs are missing are skipped."""

    def __missing__(self, name):
        try:
            mod = importlib.import_module(name)
        except FileNotFoundError as e:  # campaign inputs live on the Levante /work tree; any other missing file fails
            norm = os.path.normpath
            overrides = {norm(os.environ[k]) for k in ("MOST_NPZ", "MOST_BENCH", "MOST_TABLES") if k in os.environ}
            if "MOST_NPZ" in os.environ:
                overrides.add(norm(os.environ["MOST_NPZ"]) + ".json")  # an NPZ cache carries a JSON manifest beside it
            f = norm(str(e.filename))
            if not (pathlib.PurePath(f).is_relative_to(CAMPAIGN_ROOT) or f in overrides):
                raise
            pytest.skip(f"MOST revisit data for {name} not available: {e}")
        self[name] = mod
        return mod


@pytest.fixture(scope="module")
def mods():
    """The scripts directory is on sys.path, and its modules in sys.modules, only while this file runs."""
    import jax

    before, saved_path, saved_x64 = set(sys.modules), list(sys.path), jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)  # the scripts need it; their own switch at first import lasts one test
    sys.path.insert(0, str(HERE))
    try:
        yield _Mods()
    finally:
        sys.path[:] = saved_path  # the scripts also insert their own directory on import
        jax.config.update("jax_enable_x64", saved_x64)  # some scripts switch x64 on at import
        for name in set(sys.modules) - before:
            if pathlib.Path(getattr(sys.modules[name], "__file__", None) or "/").resolve().parent == HERE:
                del sys.modules[name]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_from_repo_copy(mods, name):
    assert pathlib.Path(mods[name].__file__).resolve().parent == HERE  # no same-named module shadows the copy


def test_groups_tendency_and_physical_site(mods):
    g = mods["groups"]
    t = np.array([0.0, 1800.0, 3600.0, 7200.0, 9000.0])
    x = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
    out = g.tendency(x, t, 1800.0)
    np.testing.assert_allclose(out[1], 2.0 / 3600.0)
    assert np.isnan(out[2]) and np.isnan(out[3])  # a 3600 s gap is not one native cadence
    assert g.by_phys({"cardington_flux2m": 1.0, "cardington_flux10m": 3.0, "cabauw": 5.0}) == {"cardington": 2.0, "cabauw": 5.0}


def test_local_scaling_rmse(mods):
    assert mods["local_scaling"].rmse(np.array([3.0, -4.0])) == pytest.approx(np.sqrt(12.5))


def test_zi_exp_score_model_form_a_is_exponential_factor(mods):
    z = mods["zi_exp_score"]
    zeta, eta = np.array([0.2, -0.5]), np.array([0.3, 0.1])
    np.testing.assert_allclose(z.model("A", zeta, eta, 0.7), z.G.ref("h", zeta) * np.exp(0.7 * eta))
    pred = np.array([2.0, 0.5])
    assert z.lrmse(np.array([np.e, np.e ** 3]) * pred, pred) == pytest.approx(np.sqrt(5.0))  # log-MAE gives 2


def test_windfix_pair_fit_recovers_offset_line(mods):
    w = mods["windfix"]
    x = np.linspace(2.0, 12.0, 50)
    for how in ("tls", "ols", "ols_reverse"):
        c, b, n = w.pair_fit(x, 1.1 * x + 0.22, how)
        assert (c, b, n) == (pytest.approx(1.1), pytest.approx(0.22), 50)
    y = 1.1 * x + 0.22 + 0.5 * np.sin(7.0 * x)  # scattered: the three estimators must differ as their definitions say
    ev, evec = np.linalg.eigh(np.cov(x, y))
    slopes = {"ols": np.polyfit(x, y, 1)[0], "ols_reverse": 1 / np.polyfit(y, x, 1)[0], "tls": evec[1, 1] / evec[0, 1]}
    assert slopes["ols"] < slopes["tls"] < slopes["ols_reverse"]
    for how, c in slopes.items():
        b = np.polyfit(y, x, 1) if how == "ols_reverse" else None
        intercept = -b[1] / b[0] if how == "ols_reverse" else (np.polyfit(x, y, 1)[1] if how == "ols" else y.mean() - c * x.mean())
        assert w.pair_fit(x, y, how)[:2] == (pytest.approx(c), pytest.approx(intercept))
    assert w.pair_fit(x, -x + 20.0) is None  # a falling relation is no sensor relation


def test_windfix_loso_params_flags_bounds(mods):
    p = {"a0": 4.0, "a_inf": 0.5, "zc": 1.0, "pr0": 1.0,
         "diagnostics": {"momentum": {"at_bound": [False]}, "heat": {"at_bound": [True]}}}
    assert mods["windfix_loso"].params(p) == {"a0": 4.0, "a_inf": 0.5, "zc": 1.0, "pr0": 1.0, "at_bound": True}
    assert mods["windfix_loso"].params(None) is None
    for m_b, h_b in ((True, False), (False, False)):
        p["diagnostics"] = {"momentum": {"at_bound": [False, False, m_b]}, "heat": {"at_bound": [False, h_b]}}
        assert mods["windfix_loso"].params(p)["at_bound"] is m_b


def test_windfix_compare_phi_branches(mods):
    c = mods["windfix_compare"]
    j3 = {"a0": 4.0, "a_inf": 0.5, "zc": 1.0, "pr0": 0.9}
    zeta = np.array([-0.5, 1.0])
    np.testing.assert_allclose(c.phi("dyer", "m", zeta, j3), [9 ** -0.25, 6.0])
    np.testing.assert_allclose(c.phi("J3", "h", zeta, j3), [0.9 * 9 ** -0.5, 0.9 + 0.5 + 3.5 * 0.5])


def test_sensor_audit_even_days(mods):
    t = np.array([0, 86399, 86400, 2 * 86400 + 1800], dtype=np.int64)  # table time: integer seconds (period end)
    assert list(mods["sensor_audit"].even(xr.Dataset(coords={"time": t}))) == [True, True, False, True]


def test_r7_bias_and_displacement_shift(mods):
    r = mods["r7"]
    ph = np.exp(np.array([-1.0, -2.0, 6.0, 1.0]))
    ph[3] = -1.0  # sign-mixed row dropped
    pr = np.array([2.0, 0.5, 3.0, 1.5])
    assert r.bias_of(ph * pr, pr) == pytest.approx(-1.0)  # median of (-1, -2, 6); mean would be 1
    v = {"z1": np.array([2.0]), "z2": np.array([8.0]), "inv_l": np.array([0.1]), "phi": np.array([1.0])}
    zeta, phi = r.shift(v, 1.0)
    np.testing.assert_allclose(zeta, np.sqrt(7.0) * 0.1)
    np.testing.assert_allclose(phi, np.log(4.0) / np.log(7.0))


def test_dyercheck_probe_summary_counts_better_sites(mods):
    s = mods["dyercheck_probe"].summary({"a": -0.02, "b": 0.01, "c": -0.03})
    assert (s["median"], s["sites_better"], s["n"]) == (-0.02, 2, 3)


@pytest.mark.parametrize("path,skips,env", [(CAMPAIGN_ROOT + "/out/x.json", True, None),
                                            ("/tmp/not_campaign.json", False, None),
                                            (CAMPAIGN_ROOT + "_other/x.json", False, None),
                                            (CAMPAIGN_ROOT + "/../elsewhere/x.json", False, None),
                                            ("/tmp/alt.npz.json", True, ("MOST_NPZ", "/tmp/alt.npz")),
                                            ("/tmp/alt_bench.json.json", False, ("MOST_BENCH", "/tmp/alt_bench.json"))])
def test_only_missing_campaign_inputs_skip(monkeypatch, path, skips, env):
    for k in ("MOST_NPZ", "MOST_BENCH", "MOST_TABLES"):
        monkeypatch.delenv(k, raising=False)
    if env:
        monkeypatch.setenv(*env)
    def missing(name):
        raise FileNotFoundError(2, "No such file or directory", path)
    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(pytest.skip.Exception if skips else FileNotFoundError):
        _Mods()["windfix"]
