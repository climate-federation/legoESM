"""Direct tests for scripts/validate/amip_bias/ppe_report.py.

Synthetic run tree: the config diff lists exactly the differing leaves, the
before/after table lists the shrunk biases with the right amounts, and the
page is self-contained (inline images, no script, no external URL).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "ppe_report.py")

PNG = (b"\x89PNG\r\n\x1a\n" + b"\0" * 64)


@pytest.fixture
def rp(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("ppe_report", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.rb, "ROOT", str(tmp_path))
    return mod


def _run(root, name, cfg, commit="abc", dirty=False):
    d = root / name
    d.mkdir()
    (d / "run_manifest.json").write_text(json.dumps({
        "legoESM": {"commit": commit},
        "reproducibility": {"git_dirty": dirty},
        "config": {"resolved_config": cfg}}))


def _score(d, name, biases):
    (d / f"{name}.json").write_text(json.dumps({"member": name, "metrics": {
        k: {"bias": b} for k, b in biases.items()}}))


def test_config_diff_and_before_after(rp, tmp_path):
    _run(tmp_path, "ctl", {"a": 1, "out": {"dir": "x", "n": 2}})
    _run(tmp_path, "arm", {"a": 1, "out": {"dir": "y", "n": 2}, "new": True},
         dirty=True)
    _, c = rp.run_info("ctl")
    commit, r = rp.run_info("arm")
    assert commit == "abc (dirty)"
    assert rp.config_diff(c, r) == [("new", "<absent>", True),
                                    ("out.dir", "x", "y")]
    ba = rp.before_after(
        {"metrics": {"rsut@GLOBAL": {"bias": {"CERES": -6.0}},
                     "clt@GLOBAL": {"bias": {"ERA5": 1.0, "CCI": "absent"}}}},
        {"metrics": {"rsut@GLOBAL": {"bias": {"CERES": 2.0}},
                     "clt@GLOBAL": {"bias": {"ERA5": -3.0, "CCI": 1.0}}}})
    assert ("rsut@GLOBAL", "CERES", -6.0, 2.0, 4.0) in ba
    assert ("clt@GLOBAL", "ERA5", 1.0, -3.0, -2.0) in ba
    assert len(ba) == 2                       # non-numeric source skipped


def test_page_is_self_contained(rp, tmp_path):
    _run(tmp_path, "ctl", {"a": 1})
    _run(tmp_path, "arm", {"a": 2})
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "maps_ctl.png").write_bytes(PNG)
    (maps / "diff_arm_minus_ctl.png").write_bytes(PNG)
    sc = tmp_path / "scores"
    sc.mkdir()
    _score(sc, "ctl", {"rsut@GLOBAL": {"CERES": -6.0}})
    _score(sc, "arm", {"rsut@GLOBAL": {"CERES": -1.5}})
    page = rp.build(["ctl", "arm"], sc, maps, notes=["commit a vs b <same>"])
    assert "<p>NOTE: commit a vs b &lt;same&gt;</p>" in page
    assert page.count("data:image/png;base64,") == 2
    assert "<script" not in page and "http://" not in page and "https://" not in page
    assert "a: 1 -&gt; 2" in page
    assert "arm: 1 shrank, 0 grew, of 1" in page and "+4.5" in page
