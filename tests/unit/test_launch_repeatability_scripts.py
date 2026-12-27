"""#2867 instruments: the launch-repeatability probe must count distinct
results, and the digest-divergence plot must find the first differing step."""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(rel):
    spec = importlib.util.spec_from_file_location(pathlib.Path(rel).stem, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe = _load("scripts/validate/gpu_launch_repeatability.py")
plot = _load("scripts/plot/plot_step_digest_divergence.py")


def test_probe_exit_code_counts_distinct_results(monkeypatch, capsys):
    monkeypatch.setattr(probe, "run", lambda *a: ["RESULT a gpu"] * 3)
    assert probe.main(["--launches", "3", "--xla-flags", ""]) == 0
    monkeypatch.setattr(probe, "run", lambda *a: ["RESULT a gpu", "RESULT b gpu"])
    assert probe.main(["--launches", "2", "--xla-flags", ""]) == 1
    assert "2 distinct result(s) over 2 launches" in capsys.readouterr().out


def test_probe_refuses_cpu_launches(monkeypatch):
    monkeypatch.setattr(probe, "run", lambda *a: ["RESULT a cpu"] * 2)
    with pytest.raises(SystemExit, match="GPU"):
        probe.main(["--launches", "2", "--xla-flags", ""])


def test_probe_refuses_a_single_launch():
    with pytest.raises(SystemExit):
        probe.main(["--launches", "1"])


def test_probe_default_flags_are_the_startup_gpu_flags():
    from legoesm.runtime.backend import (
        installed_jaxlib_version, repeatable_reduction_flags)
    if not repeatable_reduction_flags(installed_jaxlib_version()):
        pytest.skip("installed jaxlib older than the verified minimum")
    assert "--xla_gpu_experimental_enable_fusion_autotuner=false" in probe.default_flags()


def test_probe_runs_a_real_launch_on_cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    out = probe.run(2, 64, 16, "")
    assert len(out) == 2 and out[0] == out[1] and out[0].endswith("cpu")


def test_default_gpu_flags_give_one_result_over_fresh_launches():
    """#2867 on a GPU: twelve fresh compiles of a fp64 (10242, 16) row sum agree
    bitwise under the start-up flags.  Probabilistic as a regression guard:
    without the fix twelve launches all agree with P < 1 % at the 5:3 split
    measured on jaxlib 0.9.2, ~20 % at the 7:1 split on 0.10.0.  Skipped
    where the launch runs on CPU."""
    from legoesm.runtime.backend import (
        installed_jaxlib_version, repeatable_reduction_flags)
    if not repeatable_reduction_flags(installed_jaxlib_version()):
        pytest.skip("installed jaxlib older than the verified minimum")
    first = probe.run(1, 64, 16, "")[0]
    if not first.endswith(" gpu"):
        pytest.skip("no GPU")
    out = probe.run(12, 10242, 16, probe.default_flags())
    assert len(set(out)) == 1, out


def _log(path, lines):
    path.mkdir()
    (path / "digest_steps_r0.log").write_text("\n".join(lines) + "\n")


def test_digest_compare_finds_first_differing_step(tmp_path):
    _log(tmp_path / "a", ["step=1 state=aa/2 phys=pp/1", "step=2 state=bb/2 phys=pp/1"])
    _log(tmp_path / "b", ["step=1 state=aa/2 phys=pp/1", "step=2 state=XX/2 phys=pp/1"])
    rows = plot.compare(plot.read_digests(str(tmp_path / "a")),
                        plot.read_digests(str(tmp_path / "b")))
    assert rows == [(1, []), (2, ["state"])]


def test_digest_reader_refuses_a_repeated_step(tmp_path):
    _log(tmp_path / "a", ["step=1 state=aa/2", "step=1 state=bb/2"])
    with pytest.raises(SystemExit, match="twice"):
        plot.read_digests(str(tmp_path / "a"))


@pytest.mark.parametrize("line", ["step=1", "step=1 state=aa/2 state=bb/2"])
def test_digest_reader_refuses_empty_or_duplicate_parts(tmp_path, line):
    _log(tmp_path / "a", [line])
    with pytest.raises(SystemExit):
        plot.read_digests(str(tmp_path / "a"))


def test_digest_compare_refuses_disjoint_logs(tmp_path):
    _log(tmp_path / "a", ["step=1 state=aa/2"])
    _log(tmp_path / "b", ["step=2 state=aa/2"])
    with pytest.raises(SystemExit):
        plot.compare(plot.read_digests(str(tmp_path / "a")),
                     plot.read_digests(str(tmp_path / "b")))


def test_plot_main_writes_png(tmp_path):
    _log(tmp_path / "a", ["step=1 state=aa/2", "step=2 state=bb/2"])
    _log(tmp_path / "b", ["step=1 state=aa/2", "step=2 state=cc/2"])
    out = tmp_path / "fig.png"
    assert plot.main(["--pair", "x", str(tmp_path / "a"), str(tmp_path / "b"),
                      "--dt", "225", "--out", str(out)]) == 0
    assert out.stat().st_size > 0
