"""Controls of the #2208 updraught probe (scripts/validate/ifs_updraught_top_2208.py).

``oracle_fixtures/bechtold_ifs_2208.json``: OpenIFS 8f6f722 CUMASTRN on the probe's five
synthetic columns (part ``openifs``): type, base, top [hPa], heating [W m-2] and the
kinetic energy of the updraught [m2 s-2]."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from scripts.validate import ifs_updraught_top_2208 as probe
from scripts.validate.shared.ifs_column import _DX, _deep_column, _kwargs

_OPENIFS = json.loads((Path(__file__).parents[1] / "atmosphere" / "oracle_fixtures"
                       / "bechtold_ifs_2208.json").read_text())


@pytest.mark.parametrize("name", probe.SYNTHETIC)
def test_port_ends_the_updraught_where_openifs_does(name):
    col = probe.synthetic(name)
    _, o, stages = probe.run(col, config=probe.OPENIFS)
    want = dict(_OPENIFS[name])
    energy = np.array(want.pop("kinetic_energy"))
    assert probe.summary(o, stages, col) == pytest.approx(want, rel=1e-9)
    np.testing.assert_allclose(stages["ascent"]["pkineu"][0, 1:], energy, rtol=1e-9, atol=0)
    a = stages["ascent"]
    np.testing.assert_array_equal(a["condensed"][0], a["zbuo"][0] != 0.0)
    # the table that names the term rebuilds the port's kinetic energy level by level
    rows = probe.level_table(stages)
    alive = [r for r in rows if r.get("ends") == ""]
    assert len(alive) == np.count_nonzero(energy) - 1          # all but the cloud base
    np.testing.assert_allclose([r["k"] for r in alive], [r["k_port"] for r in alive], rtol=1e-9)
    assert rows[-1]["ends"] == "kinetic energy" and rows[-1]["k"] < 0.0


def test_scaled_entrainment_moves_the_updraught_and_not_the_trigger():
    col = probe.synthetic("sigma L60")
    base, less = (probe.summary(*probe.run(col, config=probe.OPENIFS, scale=k)[1:], col)
                  for k in (None, {"entrorg": 0.5}))
    for k in ("trigger_type", "trigger_base", "trigger_top", "departure", "base"):
        assert less[k] == base[k]
    assert (base["type"], less["type"]) == (2, 1)
    assert less["top"] < base["top"] - 50.0


def test_probe_only_observes():
    col = probe.synthetic("sigma L32")
    out, _, _ = probe.run(col)
    T, q, pf, ph = (np.asarray(a, np.float64) for a in _deep_column(nlev=32))
    plain, _, _ = bechtold_convection(
        T, q, pf, ph, config=BechtoldConfig(use_ifs_ascent=True, dx_m=_DX), **_kwargs(*T.shape))
    for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(plain), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0)


def test_layer_means_and_split_keep_the_column():
    src = np.array([[100.0, 300.0, 600.0, 1000.0]])
    x = np.array([[1.0, 2.0, 5.0]])
    np.testing.assert_allclose(probe.layer_means(x, src, np.array([[100.0, 450.0, 1000.0]])),
                               [[(200.0 * 1 + 150.0 * 2) / 350.0, (150.0 * 2 + 400.0 * 5) / 550.0]],
                               rtol=1e-14)
    with pytest.raises(ValueError, match="does not cover"):
        probe.layer_means(x, src, np.array([[50.0, 1000.0]]))
    src = np.linspace(200.0, 1.0e5, 9)[None]
    x = 280.0 + 10.0 * np.sin(np.arange(8.0))[None]
    fine, edges = probe.split_layers(x, src, 4)
    assert fine.shape == (1, 32) and np.ptp(fine[0, 8:12]) > 0.1      # a profile, not a copy
    np.testing.assert_allclose(probe.layer_means(fine, edges, src), x, rtol=1e-12)


def test_buoyancy_at_the_base_is_preset_and_not_taken_for_condensation():
    col = probe.synthetic("sigma L60")
    _, _, stages = probe.run(col, config=probe.OPENIFS, base_buoyancy=True)
    t, a = stages["trigger"], stages["ascent"]
    base = a["kcbot"][0]
    assert a["zbuo"][0, base] == pytest.approx(
        t["buoy"][0, base] * a["tvenh"][0, base] / constants.g, rel=1e-12)
    assert a["zbuo"][0, base] > 0.1 and not a["condensed"][0, base]
    rows = probe.level_table(stages)
    np.testing.assert_allclose(*zip(*((r["k"], r["k_port"]) for r in rows if r.get("ends") == "")),
                               rtol=1e-9)


def test_top_layer_of_the_sounding_has_mass():
    for n in (20, 101, 102, 140):
        assert np.all(np.diff(np.asarray(_deep_column(nlev=n)[3])) > 0.0)


def test_table_names_the_branch_that_ended_the_updraught():
    """Where nothing condenses CUASCN stops the updraught without the energy test."""
    _, _, stages = probe.run(probe.synthetic("sigma L60"), config=probe.OPENIFS)
    ended = probe.level_table(stages)[-1]["level"]
    condensed = stages["ascent"]["condensed"] = stages["ascent"]["condensed"].copy()
    condensed[0, ended] = False
    assert probe.level_table(stages)[-1]["ends"] == "no condensation"


def test_report_refuses_grids_from_different_columns(tmp_path):
    for grid, sample in (("a", 1), ("b", 2)):
        np.savez(tmp_path / f"columns_{grid}.npz", grid=grid, nlev=3, hours=["-"], sample=sample)
    with pytest.raises(ValueError, match="different columns"):
        probe.read_columns(tmp_path)


def test_comparison_counts_what_it_says():
    """Six columns by hand: kept deep, lost by one layer, lost by more, no convection
    after a deep trigger, new deep, not deep at the trigger."""
    nan, a = np.nan, np.array
    ref = dict(type=a([1, 1, 1, 1, 2, 1]), top=a([300.0, 300.0, 300.0, 300.0, 850.0, 300.0]),
               heating=a([100.0, 100.0, 100.0, 100.0, 0.0, 0.0]))
    s = dict(type=a([1, 2, 2, 0, 1, 2]), trigger_type=a([1, 1, 1, 1, 1, 2]),
             base=a([900.0, 900.0, 900.0, nan, 900.0, 900.0]),
             top=a([350.0, 720.0, 850.0, nan, 600.0, 720.0]),
             next_top=a([320.0, 690.0, 810.0, nan, 560.0, 690.0]), rain=np.zeros(6),
             heating=a([100.0, 0.0, 0.0, 0.0, 100.0, 0.0]))
    r = probe.compare_columns(s, ref)
    assert r["types"] == [1, 2, 3, 0]
    assert (r["trigger_deep_lost"], r["deep_in_both"], r["deep_not_in_reference"]) == (3, 1, 1)
    assert (r["lost_by_one_layer"], r["lost_by_more"], r["lost_no_convection"]) == (1, 1, 1)
    assert r["reference_deep_not_deep"] == dict(
        trigger=1, one_layer=1, more_than_one_layer=1, no_convection=1)
    assert r["same_type"] == pytest.approx(1.0 / 6.0)
    assert r["top_minus_reference_hpa"][1] == 50.0
    assert r["heating_rms_difference_w_m2"] == pytest.approx(np.sqrt(4.0e4 / 6.0))
