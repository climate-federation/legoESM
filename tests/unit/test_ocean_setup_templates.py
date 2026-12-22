"""Tests for the ocean ``setup:`` selector and the idealized-case templates.

Issue #388 Ask#2: the idealized ocean experiments
(``legoesm.ocean.experiments.AVAILABLE_EXPERIMENTS``) used to be reachable only
from Python. A template can now name one via a top-level ``setup:`` block, which
``OceanExperimentConfig`` validates (against the live registry + the
experiment's ``grid_support`` + the matrix grid set) and routes by EXACT match
to the existing matrix runner (``run_ocean_test_matrix.py --only =<name>``) —
keeping the *setup* axis distinct from the ``ocean:`` physics *recipe*.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

from legoesm.ocean.config import OceanExperimentConfig
from legoesm.ocean.experiments import AVAILABLE_EXPERIMENTS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OCEAN_TEMPLATES = _REPO_ROOT / "config" / "templates" / "ocean"

# Registry experiments deliberately NOT (yet) exposed as templates, with the
# reason — keeps coverage honest (no silent gap).  Shrink as templates are
# added; the *_NO_EXACT_CASE entries can only be wired once the matrix runner
# gains a single canonical case for them.
_NO_EXACT_MATRIX_CASE = {
    "rest_state",     # matrix has only rest_state_{stratified,uniform}_{no,with}_land
    "baroclinic",     # matrix exposes baroclinic_gyre*, not a bare `baroclinic` case
    "regional_gyre",  # matrix exposes single_gyre / *_regional, not `regional_gyre`
}
_PROCEDURAL_DEFERRED = {
    "dino", "neverworld2_lite", "isomip_plus",  # Levy grid / ice-shelf / grid-restricted
}
_EXACT_CASE_TODO: set[str] = set()
# exact-match experiments not yet templated — now EMPTY: every experiment with a
# single exact matrix case ships a template. Only the procedural-deferred and
# no-exact-matrix-case experiments above remain unwired (with documented
# reasons). Re-populate only if a NEW exact-match experiment is registered.


def _ocean_template_paths() -> list[Path]:
    return sorted(_OCEAN_TEMPLATES.glob("*.yaml"))


def _is_harness(cfg) -> bool:
    """A bench template carrying run_bench.py harness keys (#2113)."""
    from legoesm.ocean.config import _is_bench_harness  # noqa: PLC0415
    return _is_bench_harness(cfg.get("setup"))


def _run_bench_parse(argv):
    """Parse *argv* with the REAL run_bench.py CLI (catalog for the harness)."""
    sys.path.insert(0, str(_REPO_ROOT))
    from scripts.run import run_bench  # noqa: PLC0415
    return run_bench._parse_args(argv)


def _matrix_case_pairs() -> set[tuple[str, str]]:
    """The live (case, grid_type) catalog from the matrix runner."""
    sys.path.insert(0, str(_REPO_ROOT / "scripts" / "matrix"))
    import run_ocean_test_matrix as M  # noqa: PLC0415
    return {(c.case, c.grid_type) for c in M._build_test_matrix()}


# --------------------------------------------------------------------- templates
class TestOceanSetupTemplates:
    def test_templates_exist(self):
        assert _ocean_template_paths(), f"no setup templates under {_OCEAN_TEMPLATES}"

    @pytest.mark.parametrize("path", _ocean_template_paths(),
                             ids=lambda p: p.name)
    def test_template_validates_and_runs(self, path):
        cfg = OceanExperimentConfig.from_yaml(str(path))
        assert cfg.get("model.type") == "ocean_only"
        name = cfg.get("setup.name")
        grid = cfg.get("setup.grid")
        assert name in AVAILABLE_EXPERIMENTS, name
        cfg.validate_strict()
        cmd = cfg.run_command(str(path))
        if _is_harness(cfg):
            assert cmd.startswith("python scripts/run/run_bench.py ")
            assert f"--grid {grid}" in cmd
            return
        assert "run_ocean_test_matrix.py" in cmd
        assert f"--only ={name}" in cmd          # EXACT match, not substring
        assert f"--grid {grid}" in cmd
        assert "run_omip_core2.py" not in cmd


# ----------------------------------------------------------------- selector unit
class TestSetupSelectorValidation:
    def _cfg(self, setup, **extra):
        d = {"model": {"type": "ocean_only"}, "setup": setup}
        d.update(extra)
        return OceanExperimentConfig.from_dict(d)

    def test_valid_setup_passes(self):
        self._cfg({"name": "lock_exchange", "grid": "latlon"}).validate_strict()

    def test_unknown_experiment_name_raises(self):
        with pytest.raises(ValueError, match="not a known experiment"):
            self._cfg({"name": "no_such_case", "grid": "latlon"}).validate_strict()

    def test_grid_not_in_matrix_set_raises(self):
        # gridless experiment (no grid_support) still rejects a non-matrix grid
        with pytest.raises(ValueError, match="not a valid matrix grid"):
            self._cfg({"name": "barotropic_wave", "grid": "nonsense"}).validate_strict()

    def test_unsupported_grid_for_experiment_raises(self):
        # acc_channel supports only *_channel grids (grid_support gate)
        with pytest.raises(ValueError, match="not supported by experiment"):
            self._cfg({"name": "acc_channel", "grid": "latlon"}).validate_strict()

    def test_unknown_setup_field_raises(self):
        with pytest.raises(ValueError, match="unknown setup field"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "gird": "typo"}).validate_strict()

    def test_non_mapping_setup_raises(self):
        with pytest.raises(ValueError, match="must be a mapping"):
            self._cfg("lock_exchange").validate_strict()

    def test_missing_grid_raises(self):
        with pytest.raises(ValueError, match="setup.grid must be"):
            self._cfg({"name": "lock_exchange"}).validate_strict()

    def test_ocean_overrides_with_setup_raise(self):
        with pytest.raises(ValueError, match="not applied to a named"):
            self._cfg({"name": "lock_exchange", "grid": "latlon"},
                      ocean={"A_h": 1234.0}).validate_strict()

    def test_bad_run_control_raises(self):
        with pytest.raises(ValueError, match="setup.levels must be"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "levels": 0}).validate_strict()
        with pytest.raises(ValueError, match="setup.dt_seconds must be"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "dt_seconds": -1.0}).validate_strict()

    def test_bool_levels_rejected(self):
        # ``levels: true`` must NOT coerce to 1
        with pytest.raises(ValueError, match="setup.levels must be"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "levels": True}).validate_strict()

    def test_nonfinite_dt_rejected(self):
        with pytest.raises(ValueError, match="setup.dt_seconds must be"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "dt_seconds": float("inf")}).validate_strict()

    def test_quick_must_be_bool(self):
        with pytest.raises(ValueError, match="setup.quick must be a bool"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "quick": "yes"}).validate_strict()


# --------------------------------------------------------------- run_command map
class TestSetupRunCommand:
    def _cfg(self, setup):
        return OceanExperimentConfig.from_dict(
            {"model": {"type": "ocean_only"}, "setup": setup,
             "output": {"path": "out/x/"}})

    def test_minimal_command_exact_match(self):
        cmd = self._cfg({"name": "lock_exchange", "grid": "latlon"}).run_command()
        assert "--only =lock_exchange" in cmd
        assert "--grid latlon" in cmd
        assert "--output out/x/" in cmd
        # nothing pinned => no run-control flags leaked from OMIP defaults
        for flag in ("--levels", "--dt ", "--days", "--quick", "--resolution"):
            assert flag not in cmd, flag

    def test_run_controls_mapped(self):
        cmd = self._cfg({
            "name": "lock_exchange", "grid": "latlon",
            "levels": 20, "dt_seconds": 30.0, "duration_days": 0.5,
            "resolution": "72x144", "quick": True,
        }).run_command()
        assert "--levels 20" in cmd
        assert "--dt 30.0" in cmd
        assert "--days 0.5" in cmd
        assert "--resolution 72x144" in cmd
        assert "--quick" in cmd

    def test_signature_tracks_setup_grid(self):
        a = self._cfg({"name": "lock_exchange", "grid": "latlon"}).signature()
        b = self._cfg({"name": "lock_exchange", "grid": "latlon_regional"}).signature()
        assert a != b, "signature must change with setup.grid"

    def test_signature_ignores_omip_only_overrides(self):
        # a `time:` override is a NO-OP on the matrix path -> signature must not
        # change, so init_experiment flags it (instead of silently accepting).
        base = self._cfg({"name": "lock_exchange", "grid": "latlon"})
        over = OceanExperimentConfig.from_dict(
            {"model": {"type": "ocean_only"},
             "setup": {"name": "lock_exchange", "grid": "latlon"},
             "output": {"path": "out/x/"},
             "time": {"duration_days": 999}})
        assert base.signature() == over.signature()


# -------------------------------------------------------------------- coverage
class TestSetupTemplateCoverage:
    def test_shipped_templates_select_a_real_matrix_case(self):
        """Every shipped (setup.name, setup.grid) must be a concrete case in the
        live matrix catalog — the runnability guarantee (closes the gap that a
        registry name need not have an exact matrix case)."""
        pairs = _matrix_case_pairs()
        for path in _ocean_template_paths():
            cfg = OceanExperimentConfig.from_yaml(str(path))
            if _is_harness(cfg):  # covered by the run_bench CLI test below
                continue
            name, grid = cfg.get("setup.name"), cfg.get("setup.grid")
            assert (name, grid) in pairs, (
                f"{path.name}: ({name!r}, {grid!r}) is not a matrix case "
                f"(--only ={name} --grid {grid} would select nothing)")

    def test_coverage_accounting_is_complete(self):
        """No registry experiment is silently unaccounted-for: every name is
        either shipped, an explicit exact-match TODO, has no exact matrix case,
        or is a deferred procedural case."""
        shipped = {
            OceanExperimentConfig.from_yaml(str(p)).get("setup.name")
            for p in _ocean_template_paths()
        }
        buckets = [shipped, _EXACT_CASE_TODO, _NO_EXACT_MATRIX_CASE,
                   _PROCEDURAL_DEFERRED]
        accounted = set().union(*buckets)
        missing = set(AVAILABLE_EXPERIMENTS) - accounted
        assert not missing, f"unaccounted ocean experiments: {sorted(missing)}"
        # The four buckets must PARTITION the registry — pairwise disjoint
        # (sum of sizes == size of the union), so a name can never be both
        # shipped and TODO/deferred, now or after a future edit.
        assert sum(len(b) for b in buckets) == len(accounted), (
            "coverage buckets overlap: "
            f"{[sorted(a & b) for i, a in enumerate(buckets) for b in buckets[i + 1:] if a & b]}")
        # and nothing extraneous beyond the registry
        assert accounted <= set(AVAILABLE_EXPERIMENTS), (
            f"unknown names in coverage buckets: "
            f"{sorted(accounted - set(AVAILABLE_EXPERIMENTS))}")

    def test_validate_passing_but_not_instantiated_is_runner_guarded(self, monkeypatch):
        """A missing matrix case must fail even when the setup is valid."""
        monkeypatch.syspath_prepend(str(_REPO_ROOT / "scripts" / "matrix"))
        import run_ocean_test_matrix as runner

        cfg = OceanExperimentConfig.from_dict(
            {"model": {"type": "ocean_only"},
             "setup": {"name": "lock_exchange", "grid": "mpas"}})
        cfg.validate_strict()
        # This pair now ships. Plant the missing-case condition in the
        # runner's catalog while retaining the other grids and experiments.
        reduced = [case for case in runner.TEST_MATRIX
                   if (case.case, case.grid_type) != ("lock_exchange", "mpas")]
        assert len(reduced) < len(runner.TEST_MATRIX)
        monkeypatch.setattr(runner, "TEST_MATRIX", reduced)
        monkeypatch.setattr(sys, "argv", [
            "run_ocean_test_matrix.py", "--only", "=lock_exchange", "--grid", "mpas",
        ])
        monkeypatch.setattr("legoesm.core.precision.set_policy", lambda policy: None)
        for key in ("DEFAULT_NLEV", "DEFAULT_DT"):
            monkeypatch.setattr(runner, key, getattr(runner, key))
        with pytest.raises(SystemExit, match="no ocean test case matches.*lock_exchange.*mpas"):
            runner.main()


# ---------------------------------------------------------- BENCH harness #2113
class TestBenchHarnessRoute:
    def _cfg(self, setup):
        return OceanExperimentConfig.from_dict(
            {"model": {"type": "ocean_only"}, "setup": setup,
             "output": {"path": "out/x/"}})

    def test_shipped_harness_templates_parse_with_run_bench(self):
        """Every harness template's emitted argv is accepted by the real
        run_bench.py CLI and lands on the declared values."""
        shipped = [p for p in _ocean_template_paths()
                   if _is_harness(OceanExperimentConfig.from_yaml(str(p)))]
        assert shipped, "no BENCH harness template shipped"
        for path in shipped:
            cfg = OceanExperimentConfig.from_yaml(str(path))
            cfg.validate_strict()
            argv = shlex.split(cfg.run_command())[2:]
            args = _run_bench_parse(argv)
            s = cfg.get("setup")
            assert args.grid == s["grid"]
            for key in ("preset", "steps", "warmup_steps", "n_lat",
                        "timing_jsonl"):
                if key in s:
                    assert getattr(args, key) == s[key], (path.name, key)

    def test_bench_without_harness_keys_keeps_matrix_route(self):
        cmd = self._cfg({"name": "bench", "grid": "latlon"}).run_command()
        assert "run_ocean_test_matrix.py --only =bench" in cmd

    def test_full_mapping(self):
        cfg = self._cfg({"name": "bench", "grid": "tripole",
                         "preset": "orca025_like", "steps": 50,
                         "warmup_steps": 3, "n_lat": 100,
                         "timing_jsonl": "t.jsonl", "levels": 10,
                         "dt_seconds": 600.0})
        cfg.validate_strict()
        args = _run_bench_parse(shlex.split(cfg.run_command())[2:])
        assert (args.grid, args.preset, args.steps, args.warmup_steps,
                args.n_lat, args.timing_jsonl, args.nlev, args.dt) == (
            "tripole", "orca025_like", 50, 3, 100, "t.jsonl", 10, 600.0)
        assert "--output" not in cfg.run_command()

    def test_dash_leading_value_parses(self):
        cfg = self._cfg({"name": "bench", "grid": "latlon",
                         "timing_jsonl": "-t.jsonl"})
        cfg.validate_strict()
        args = _run_bench_parse(shlex.split(cfg.run_command())[2:])
        assert args.timing_jsonl == "-t.jsonl"

    @pytest.mark.parametrize("bad, match", [
        ({"preset": "orca2_like"}, "not a BENCH preset"),
        ({"preset": ["orca1_like"]}, "not a BENCH preset"),
        ({"steps": 0}, "setup.steps must be"),
        ({"steps": True}, "setup.steps must be"),
        ({"warmup_steps": -1}, "setup.warmup_steps must be"),
        ({"steps": 5, "warmup_steps": 5}, "must be < steps"),
        ({"steps": 3}, "must be < steps"),  # default warmup 5
        ({"n_lat": 100}, "grid: tripole only"),
        ({"timing_jsonl": ""}, "timing_jsonl must be"),
        ({"preset": "orca1_like", "duration_days": 1.0}, "not supported by"),
        ({"preset": "orca1_like", "quick": True}, "not supported by"),
    ])
    def test_invalid_harness_values_raise(self, bad, match):
        with pytest.raises(ValueError, match=match):
            self._cfg({"name": "bench", "grid": "latlon", **bad}).validate_strict()

    def test_harness_keys_rejected_for_other_experiments(self):
        with pytest.raises(ValueError, match="unknown setup field"):
            self._cfg({"name": "lock_exchange", "grid": "latlon",
                       "preset": "orca1_like"}).validate_strict()

    def test_harness_grid_choices(self):
        with pytest.raises(ValueError, match="not a valid matrix grid"):
            self._cfg({"name": "bench", "grid": "mpas",
                       "preset": "orca1_like"}).validate_strict()


# ------------------------------------------------------- single column #2103
_ONE_D_TEMPLATES = _REPO_ROOT / "config" / "templates" / "1d"


def _scm_cases() -> dict:
    """The live case catalog of the single-column matrix runner."""
    sys.path.insert(0, str(_REPO_ROOT / "scripts" / "matrix"))
    import run_scm_test_matrix as S  # noqa: PLC0415
    return S.CASES


def _ocean_1d_template_paths() -> list[Path]:
    return [p for p in sorted(_ONE_D_TEMPLATES.glob("*.yaml"))
            if OceanExperimentConfig.from_yaml(str(p)).get("model.type")
            in ("ocean", "ocean_only")]


class TestOceanColumnTemplates:
    def _cfg(self, setup):
        return OceanExperimentConfig.from_dict(
            {"model": {"type": "ocean_only"}, "setup": setup})

    def test_ocean_scm_names_are_runner_cases(self):
        from legoesm.ocean.config import _OCEAN_SCM_CASES  # noqa: PLC0415
        assert set(_OCEAN_SCM_CASES) <= set(_scm_cases())

    def test_shipped_1d_templates_name_a_real_scm_case(self):
        paths = _ocean_1d_template_paths()
        assert paths, f"no ocean templates under {_ONE_D_TEMPLATES}"
        cases = _scm_cases()
        for path in paths:
            cfg = OceanExperimentConfig.from_yaml(str(path))
            cfg.validate_strict()
            name = cfg.get("setup.name")
            assert name in cases, (path.name, name)
            assert shlex.split(cfg.run_command()) == [
                "python", "scripts/matrix/run_scm_test_matrix.py", name]

    def test_unknown_column_case_raises(self):
        with pytest.raises(ValueError, match="not a known experiment"):
            self._cfg({"name": "lock_exchange", "grid": "column"}).validate_strict()

    def test_column_case_on_3d_grid_raises(self):
        with pytest.raises(ValueError, match="not a known experiment"):
            self._cfg({"name": "ocean_convective_deepening",
                       "grid": "latlon"}).validate_strict()

    @pytest.mark.parametrize("over", [{"levels": 10}, {"dt_seconds": 60.0},
                                      {"duration_days": 1.0}, {"quick": True}])
    def test_overrides_rejected(self, over):
        with pytest.raises(ValueError, match="not supported by"):
            self._cfg({"name": "ocean_convective_deepening", "grid": "column",
                       **over}).validate_strict()
