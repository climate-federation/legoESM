"""Direct C4 runner/scorer controls, including restart and non-vacuity plants."""

from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.core.numerics_mode import current_numerics
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean import bulk_flux_omip as bulk

from scripts.validate.ocean_fidelity.orca2_l4 import (
    nemo_testcase_l4_orca2_round345_decision188_gate as decision188,
)
from scripts.validate.ocean_fidelity.testcases.nemo_coupled_c_ladder_acquisition import (
    c4_year_runner as runner,
)
from scripts.validate.ocean_fidelity.testcases.nemo_coupled_c_ladder_acquisition import (
    c4_year_scorer as scorer,
)
from scripts.validate.ocean_fidelity.testcases.nemo_coupled_c_ladder_acquisition import (
    scorer as c_ladder_scorer,
)

REF_C4 = Path(
    "/data/abyssal/dbalwada/nemo-testcases-l2/phase3/si3_rounds/round31/"
    "oracle_coupled_c_ladder/REF_C4"
)
MATH = "libm-cpu"


@pytest.fixture(scope="module")
def real_carry_template() -> bulk.NemoORCA2SI3Carry:
    """Use the production carry treedef with scalar-sized test leaves."""

    carry, _forcing, _sponge, _card, _model = c_ladder_scorer._c2_cold_start(
        REF_C4, n_steps=2, math_mode=MATH
    )

    def scalar_leaf(value):
        if isinstance(value, int):
            return value
        array = np.asarray(value)
        scalar = array.reshape(-1)[0] if array.size else 0
        return jnp.asarray(scalar, dtype=array.dtype)

    small = jax.tree_util.tree_map(scalar_leaf, carry)
    leaves, _ = jax.tree_util.tree_flatten(small)
    assert len(leaves) == jax.tree_util.tree_structure(small).num_leaves
    return small._replace(kt=1)


def _carry(
    template: bulk.NemoORCA2SI3Carry, seed: float, kt: int
) -> bulk.NemoORCA2SI3Carry:
    def seeded(value):
        if isinstance(value, int):
            return value
        array = np.asarray(value)
        if array.dtype.kind in "fc":
            return jnp.asarray(seed, dtype=array.dtype)
        return jnp.asarray(array, dtype=array.dtype)

    return jax.tree_util.tree_map(seeded, template)._replace(kt=int(kt))


def _pair(carry: bulk.NemoORCA2SI3Carry) -> bulk.NemoORCA2SI3Carry:
    def update(value):
        array = jnp.asarray(value)
        if array.dtype.kind in "fc":
            return array + jnp.asarray(1.0, dtype=array.dtype)
        return array

    return jax.tree_util.tree_map(update, carry)._replace(kt=carry.kt + 2)


def _reference(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "C_DECK_RECEIPT.json").write_text(
        json.dumps({"status": "PASS_EXACT_R339_R5_DECK_ICE5", "rung": "C4"}) + "\n",
        encoding="utf-8",
    )
    return root


def _assert_tree_bits_equal(left, right) -> None:
    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    assert left_tree == right_tree
    for got, want in zip(left_leaves, right_leaves, strict=True):
        got_array = np.asarray(got)
        want_array = np.asarray(want)
        assert got_array.dtype == want_array.dtype
        assert got_array.shape == want_array.shape
        assert got_array.tobytes() == want_array.tobytes()


def _empty_month(month: int) -> dict:
    window = runner.year_metrics.calendar_month_day_ranges()[month - 1]
    return {
        **window,
        "format": runner.C4_METRIC_FORMAT,
        "status": "EVALUATED_COMPLETE_MONTH",
        "metrics": {},
    }


def _synthetic_reports():
    candidate = scorer._add_synthetic_ice(
        decision188.minimal_coupled_c4_year_report(sst=0.0, ke=0.0), 0.0
    )
    envelope = scorer._add_synthetic_ice(
        decision188.minimal_coupled_c4_year_report(sst=0.0, ke=0.001), 0.001
    )
    admission = decision188.minimal_coupled_c4_envelope_admission(
        envelope_report=envelope
    )
    candidate["math"] = MATH
    return candidate, envelope, admission


def test_restart_identity_compiled_pairs_save_restore_bitwise(
    tmp_path: Path, real_carry_template
) -> None:
    """N pairs straight equals k pairs + checkpoint + restore + N-k pairs."""

    cold = _carry(real_carry_template, 1.0, 1)
    executable = jax.jit(_pair).lower(cold).compile()
    straight = cold
    for _ in range(4):
        straight = executable(straight)
    jax.block_until_ready(straight)

    split = cold
    for _ in range(2):
        split = executable(split)
    jax.block_until_ready(split)
    checkpoint = tmp_path / runner.checkpoint_name(1, 4)
    runner.write_checkpoint(
        checkpoint,
        split,
        month=1,
        completed_kt=4,
        reference_root=_reference(tmp_path / "reference"),
        month_report=_empty_month(1),
        math_mode=MATH,
    )
    restored, metadata, _report = runner.restore_checkpoint(
        checkpoint, cold, tmp_path / "reference", math_mode=MATH,
        validate_calendar=False
    )
    assert metadata["next_kt"] == 5
    assert jax.typeof(restored.kt).weak_type
    assert jax.jit(_pair).lower(cold).as_text() == jax.jit(_pair).lower(restored).as_text()
    for _ in range(2):
        restored = executable(restored)
    jax.block_until_ready(restored)
    _assert_tree_bits_equal(restored, straight)


def test_checkpoint_carries_every_nemo_orca2_si3_leaf(
    tmp_path: Path, real_carry_template
) -> None:
    carry = _carry(real_carry_template, 2.0, 3)
    path = tmp_path / runner.checkpoint_name(1, 2)
    written = runner.write_checkpoint(
        path,
        carry,
        month=1,
        completed_kt=2,
        reference_root=_reference(tmp_path / "reference"),
        month_report=_empty_month(1),
        math_mode=MATH,
    )
    leaves, _ = jax.tree_util.tree_flatten(carry)
    assert written["leaf_count"] == len(leaves)
    assert written["leaf_count"] == jax.tree_util.tree_structure(carry).num_leaves
    restored, _, _ = runner.restore_checkpoint(
        path, _carry(real_carry_template, 2.0, 1), tmp_path / "reference",
        math_mode=MATH,
        validate_calendar=False,
    )
    _assert_tree_bits_equal(restored, carry)


def test_scorer_refuses_checkpoint_set_with_missing_month(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    for month in range(1, 13):
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        runner.write_checkpoint(
            tmp_path / runner.checkpoint_name(month, completed),
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=MATH,
        )
    june_kt = _empty_month(6)["end_day"] * runner.year_metrics.STEPS_PER_DAY
    (tmp_path / runner.checkpoint_name(6, june_kt)).unlink()
    with pytest.raises(scorer.C4ScoreError, match="exactly 12 months, found 11"):
        scorer.load_checkpoint_report(tmp_path)


def test_month_checkpoint_validator_refuses_wrong_carry_clock(tmp_path: Path) -> None:
    report = _empty_month(1)
    expected = report["end_day"] * runner.year_metrics.STEPS_PER_DAY
    path = tmp_path / runner.checkpoint_name(1, expected)
    metadata = {"month": 1, "completed_kt": expected - 2, "next_kt": expected - 1}
    with pytest.raises(RuntimeError, match="carry clock is not the end"):
        runner.validate_month_checkpoint(path, metadata, report)


def test_scorer_assembles_all_twelve_checkpoint_months(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    for month in range(1, 13):
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        runner.write_checkpoint(
            tmp_path / runner.checkpoint_name(month, completed),
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=MATH,
        )
    report = scorer.load_checkpoint_report(
        tmp_path, carry_template=real_carry_template
    )
    assert report["nemo_root"] == str(reference.resolve())
    assert [month["month"] for month in report["months"]] == list(range(1, 13))


def test_c4_control_passes_all_ocean_and_ice_rows() -> None:
    candidate, envelope, admission = _synthetic_reports()
    result = scorer.score_c4(candidate, envelope, admission)
    assert result["status"] == "PASS_C4_12_OF_12"
    assert result["months_passed"] == 12
    assert result["first_failure"] is None
    assert result["ocean_d188"]["verdict"] == "PASS"
    assert result["ocean_d188"]["months_passed"] == 12
    assert all(
        row["pass"]
        for month in result["months"]
        for name, row in month["quantities"].items()
        if name not in runner.ICE_KEYS and row.get("verdict_bearing") is not False
    )
    assert set(runner.ICE_KEYS) <= set(result["months"][0]["quantities"])
    assert result["ocean_reference_only_metrics"]["reason"] == (
        "Decision 188 excludes both keys from FIXED_RMS_BARS"
    )
    assert result["ocean_reference_only_metrics"]["ICE_SST"]["required_mask"] == (
        "Decision-188 ice_cover_clim.nc"
    )
    assert result["ocean_reference_only_metrics"]["candidate_reported_masks"] == [
        "UNSTAMPED"
    ]
    assert "ICE_SST" not in result["months"][0]["quantities"]
    assert "ICE_SSS" not in result["months"][0]["quantities"]
    ice = result["months"][0]["quantities"]["ICE_AREA_NH"]
    assert ice["verdict"] == "PASS"
    assert ice["monthly_mean_relative_difference"]["verdict_bearing"] is False
    assert ice["mean_daily_relative_abs_difference"] == {
        "candidate_error": 0.0,
        "envelope_error": 0.001,
        "bar": decision188.KE_FLOOR_FRACTION,
        "operator": "<=",
        "pass": True,
        "verdict_bearing": True,
    }
    assert result["ice_bar_decision"] == 233
    assert result["ice_bar"]["floor_fraction"] == decision188.KE_FLOOR_FRACTION
    assert result["ice_bar"]["envelope_multiplier"] == (
        decision188.KE_ENVELOPE_MULTIPLIER
    )
    assert "KE_FLOOR_FRACTION" in result["ice_bar"]["formula"]
    misplaced = result["months"][0]["quantities"]["ICE_MISPLACED_AREA_NH"]
    assert misplaced == {
        "candidate_value": 0.0,
        "nemo_monthly_mean_hemisphere_total": 10.0,
        "units": "1e6 km2",
        "floor_fraction": decision188.KE_FLOOR_FRACTION,
        "fixed_floor": decision188.KE_FLOOR_FRACTION * 10.0,
        "twin_value": 0.001,
        "envelope_multiplier": decision188.KE_ENVELOPE_MULTIPLIER,
        "applied_bar": decision188.KE_FLOOR_FRACTION * 10.0,
        "binding_side": "fixed",
        "fraction_of_applied_bar": 0.0,
        "operator": "<=",
        "pass": True,
        "verdict": "PASS",
        "verdict_bearing": True,
    }
    snow = result["months"][0]["quantities"]["SNOW_MISPLACED_VOLUME_NH"]
    assert snow["verdict_bearing"] is False
    assert snow["verdict"] is None
    assert result["ice_map_bar_decision"] == 238


@pytest.mark.parametrize("math_mode", runner.MATH_CHOICES)
def test_c4_scorer_accepts_and_prints_each_explicit_math(math_mode: str) -> None:
    candidate, envelope, admission = _synthetic_reports()
    candidate["math"] = math_mode
    result = scorer.score_c4(candidate, envelope, admission)
    assert result["math"] == math_mode
    assert result["status"] == "PASS_C4_12_OF_12"


def test_one_month_one_ocean_quantity_plant_flips_pass_to_fail() -> None:
    candidate, envelope, admission = _synthetic_reports()
    candidate["months"][2]["metrics"]["SST"]["rms"] = math.nextafter(0.01, math.inf)
    result = scorer.score_c4(candidate, envelope, admission)
    assert result["status"] == "FAIL_C4"
    assert result["ocean_d188"]["verdict"] == "FAIL"
    assert result["ocean_d188"]["months_passed"] == 11
    assert result["ocean_d188"]["first_failure"] == {
        "month": "M03_Mar", "quantity": "SST",
    }
    assert result["first_failure"] == {
        "month": "M03_Mar", "quantity": "SST",
    }
    assert result["months"][2]["quantities"]["SST"]["pass"] is False


def test_m08_ice_area_nh_just_above_d233_bar_fails() -> None:
    candidate, envelope, admission = _synthetic_reports()
    bar = decision188.KE_FLOOR_FRACTION
    planted = scorer._add_synthetic_ice(candidate, 0.0)
    metric = planted["months"][7]["metrics"]["ICE_AREA_NH"]
    above = math.nextafter(bar, math.inf)
    metric.update({
        "candidate_monthly_mean": 10.0 * (1.0 + above),
        "absolute_difference": 10.0 * above,
        "relative_abs_difference": above,
        "mean_daily_relative_abs_difference": above,
    })
    result = scorer.score_c4(planted, envelope, admission)
    assert result["status"] == "FAIL_C4"
    assert result["first_failure"] == {
        "month": "M08_Aug", "quantity": "ICE_AREA_NH",
    }
    row = result["months"][7]["quantities"]["ICE_AREA_NH"]
    assert row["verdict"] == "FAIL"
    assert row["mean_daily_relative_abs_difference"]["pass"] is False


def test_m08_ice_area_nh_just_below_d233_bar_passes() -> None:
    candidate, envelope, admission = _synthetic_reports()
    metric = candidate["months"][7]["metrics"]["ICE_AREA_NH"]
    below = math.nextafter(decision188.KE_FLOOR_FRACTION, 0.0)
    metric.update({
        "candidate_monthly_mean": 10.0 * (1.0 + below),
        "absolute_difference": 10.0 * below,
        "relative_abs_difference": below,
        "mean_daily_relative_abs_difference": below,
    })
    result = scorer.score_c4(candidate, envelope, admission)
    assert result["status"] == "PASS_C4_12_OF_12"


def test_equal_monthly_ice_means_with_above_bar_daily_errors_fail() -> None:
    candidate, envelope, admission = _synthetic_reports()
    metric = candidate["months"][7]["metrics"]["ICE_AREA_NH"]
    metric["mean_daily_relative_abs_difference"] = math.nextafter(
        decision188.KE_FLOOR_FRACTION, math.inf
    )
    result = scorer.score_c4(candidate, envelope, admission)
    row = result["months"][7]["quantities"]["ICE_AREA_NH"]
    assert row["monthly_mean_relative_difference"]["candidate_error"] == 0.0
    assert result["status"] == "FAIL_C4"
    assert result["first_failure"] == {
        "month": "M08_Aug", "quantity": "ICE_AREA_NH",
    }


def test_zero_ice_envelope_is_refused_before_verdict() -> None:
    candidate, envelope, admission = _synthetic_reports()
    metric = envelope["months"][0]["metrics"]["ICE_VOLUME_NH"]
    metric["candidate_monthly_mean"] = metric["nemo_monthly_mean"]
    metric["absolute_difference"] = 0.0
    metric["relative_abs_difference"] = 0.0
    metric["mean_daily_relative_abs_difference"] = 0.0
    admission = decision188.minimal_coupled_c4_envelope_admission(
        envelope_report=envelope
    )
    with pytest.raises(scorer.C4ScoreError, match="daily envelope error must be positive"):
        scorer.score_c4(candidate, envelope, admission)


def test_builtin_plants_name_ocean_and_ice_failures() -> None:
    plants = scorer.run_plants()
    assert plants["control"] == "PASS_C4_12_OF_12"
    assert plants["ocean_control"] == "PASS"
    assert plants["one_month_ocean_quantity_plant"] == "FAIL_C4_M04_Apr_SST"
    assert plants["psi_rms_fixed_bound_plant"] == "PASS_C4_12_OF_12"
    assert plants["psi_pattern_fixed_bound_plant"] == "PASS_C4_12_OF_12"
    assert plants["drake_fixed_bound_plant"] == "PASS_C4_12_OF_12"
    assert plants["psi_rms_above_applied_bar_plant"] == "FAIL_C4_M05_May_PSI"
    assert plants["psi_pattern_above_applied_bar_plant"] == "FAIL_C4_M06_Jun_PSI"
    assert plants["drake_above_applied_bar_plant"] == "FAIL_C4_M07_Jul_DRAKE"
    assert plants["negative_candidate_rms_refusal_plant"] == "PASS"
    assert plants["negative_candidate_psi_rms_refusal_plant"] == "PASS"
    assert plants["negative_candidate_drake_refusal_plant"] == "PASS"
    assert plants["candidate_psi_correlation_refusal_plant"] == "PASS"
    assert plants["twin_psi_correlation_refusal_plant"] == "PASS"
    assert plants["boolean_numeric_refusal_plant"] == "PASS"
    assert plants["candidate_ke_boolean_refusal_plant"] == "PASS"
    assert plants["twin_ke_boolean_refusal_plant"] == "PASS"
    assert plants["ice_above_bar_plant"] == "FAIL_C4_M08_Aug_ICE_AREA_NH"
    assert plants["ice_below_bar_plant"] == "PASS_C4_12_OF_12"
    assert plants["daily_cancellation_plant"] == "FAIL_C4_M08_Aug_ICE_AREA_NH"
    assert plants["ice_map_between_floor_and_twin_bound_plant"] == "PASS_C4_12_OF_12"
    assert plants["ice_map_above_applied_bar_plant"] == (
        "FAIL_C4_M09_Sep_ICE_MISPLACED_AREA_NH"
    )
    assert plants["ice_map_fixed_floor_plant"] == "PASS_C4_12_OF_12"
    assert plants["ice_map_boolean_refusal_plant"] == "PASS"
    assert plants["ice_map_negative_refusal_plant"] == "PASS"
    assert plants["ice_map_nan_refusal_plant"] == "PASS"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "candidate value is boolean, not numeric"),
        (-0.01, "candidate value is negative"),
        (math.nan, "candidate value is not finite"),
    ],
)
def test_impossible_ice_map_values_are_refused(value: object, message: str) -> None:
    candidate, envelope, admission = _synthetic_reports()
    candidate["months"][0]["metrics"]["ICE_MISPLACED_AREA_NH"][
        "candidate_value"
    ] = value
    with pytest.raises(scorer.C4ScoreError, match=message):
        scorer.score_c4(candidate, envelope, admission)


@pytest.mark.parametrize(
    ("source", "quantity", "metric", "value", "message"),
    [
        ("candidate", "SST", "rms", -0.001, "SST candidate RMS is negative"),
        (
            "candidate", "PSI", "rms_sv", -0.001,
            "PSI candidate RMS is negative",
        ),
        (
            "candidate", "DRAKE", "abs_mean_diff_sv", -0.001,
            "DRAKE candidate value is negative",
        ),
        (
            "candidate", "PSI", "pattern_corr", 1.001,
            r"PSI candidate pattern correlation must be in \[-1, 1\]",
        ),
        (
            "envelope", "PSI", "pattern_corr", -1.001,
            r"PSI twin pattern correlation must be in \[-1, 1\]",
        ),
        (
            "candidate", "SST", "rms", True,
            "SST candidate RMS is boolean, not numeric",
        ),
        (
            "candidate", "KE", "relative_rms_fraction", False,
            "KE candidate relative RMS is boolean, not numeric",
        ),
        (
            "envelope", "KE", "relative_rms_fraction", True,
            "KE twin relative RMS is boolean, not numeric",
        ),
    ],
)
def test_impossible_ocean_numeric_inputs_are_refused(
    source: str, quantity: str, metric: str, value: object, message: str
) -> None:
    candidate, envelope, admission = _synthetic_reports()
    report = candidate if source == "candidate" else envelope
    report["months"][0]["metrics"][quantity][metric] = value
    if source == "envelope":
        admission = decision188.minimal_coupled_c4_envelope_admission(
            envelope_report=envelope
        )
    with pytest.raises(scorer.C4ScoreError, match=message):
        scorer.score_c4(candidate, envelope, admission)


def test_ice_envelope_nemo_mean_must_equal_scored_nemo_mean() -> None:
    candidate, envelope, admission = _synthetic_reports()
    envelope["months"][4]["metrics"]["ICE_AREA_NH"]["nemo_monthly_mean"] = 10.1
    admission = decision188.minimal_coupled_c4_envelope_admission(
        envelope_report=envelope
    )
    with pytest.raises(scorer.C4ScoreError, match="envelope and scored NEMO means differ"):
        scorer.score_c4(candidate, envelope, admission)


def test_negative_ice_candidate_mean_is_refused() -> None:
    candidate, envelope, admission = _synthetic_reports()
    candidate["months"][0]["metrics"]["ICE_VOLUME_SH"][
        "candidate_monthly_mean"
    ] = -1.0
    with pytest.raises(scorer.C4ScoreError, match="candidate monthly mean is negative"):
        scorer.score_c4(candidate, envelope, admission)


def test_legacy_ice_report_without_daily_error_cannot_receive_verdict() -> None:
    candidate, envelope, admission = _synthetic_reports()
    del candidate["months"][0]["metrics"]["ICE_AREA_SH"][
        "mean_daily_relative_abs_difference"
    ]
    with pytest.raises(scorer.C4ScoreError, match="mean daily relative error is missing"):
        scorer.score_c4(candidate, envelope, admission)


def test_checkpoint_archive_missing_a_schema_leaf_is_refused(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    carry = _carry(real_carry_template, 3.0, 3)
    path = tmp_path / runner.checkpoint_name(1, 2)
    runner.write_checkpoint(
        path,
        carry,
        month=1,
        completed_kt=2,
        reference_root=reference,
        month_report=_empty_month(1),
        math_mode=MATH,
    )
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    payload.pop("carry_00001")
    path.unlink()
    np.savez(path, **payload)
    with pytest.raises(RuntimeError, match="archive leaves differ from its carry schema"):
        runner.inspect_checkpoint(path)


def test_checkpoint_archive_leaf_shape_must_match_declared_schema(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    path = tmp_path / runner.checkpoint_name(1, 2)
    runner.write_checkpoint(
        path,
        _carry(real_carry_template, 3.0, 3),
        month=1,
        completed_kt=2,
        reference_root=reference,
        month_report=_empty_month(1),
        math_mode=MATH,
    )
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    payload["carry_00001"] = np.asarray([payload["carry_00001"], payload["carry_00001"]])
    path.unlink()
    np.savez(path, **payload)
    with pytest.raises(RuntimeError, match="carry leaf carry_00001 disagrees"):
        runner.inspect_checkpoint(path)


def test_checkpoint_prefix_refuses_mixed_carry_treedefs(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    paths = []
    for month in (1, 2):
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        path = tmp_path / runner.checkpoint_name(month, completed)
        runner.write_checkpoint(
            path,
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=MATH,
        )
        paths.append(path)
    with np.load(paths[1], allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    metadata = json.loads(str(payload["__metadata_json__"].item()))
    metadata["treedef"] += " planted"
    payload["__metadata_json__"] = np.asarray(json.dumps(metadata, sort_keys=True))
    paths[1].unlink()
    np.savez(paths[1], **payload)
    with pytest.raises(RuntimeError, match="carry treedef changed between months"):
        runner.validate_checkpoint_prefix(tmp_path, reference, 2)


def test_checkpoint_prefix_refuses_mixed_math(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    for month, math_mode in zip((1, 2), ("libm-cpu", "fast-literal"), strict=True):
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        runner.write_checkpoint(
            tmp_path / runner.checkpoint_name(month, completed),
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=math_mode,
        )
    with pytest.raises(RuntimeError, match="math selection changed between months"):
        runner.validate_checkpoint_prefix(tmp_path, reference, 2)


def test_scorer_refuses_mixed_math_between_months(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    for month in range(1, 13):
        math_mode = "fast-literal" if month == 12 else "libm-cpu"
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        runner.write_checkpoint(
            tmp_path / runner.checkpoint_name(month, completed),
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=math_mode,
        )
    with pytest.raises(
        scorer.C4ScoreError, match="math selection changed between months"
    ):
        scorer.load_checkpoint_report(tmp_path, carry_template=real_carry_template)


def test_scorer_wraps_checkpoint_math_errors(
    monkeypatch, tmp_path: Path
) -> None:
    for month in range(1, 13):
        (tmp_path / f"c4_month{month:02d}_step{month:08d}.npz").touch()

    def invalid_checkpoint(path):
        month = int(path.name[8:10])
        return (
            {
                "month": month,
                "completed_kt": month,
                "next_kt": month + 1,
                "reference_root": str(tmp_path),
                "input_identity": {},
            },
            {
                "format": runner.C4_METRIC_FORMAT,
                "month": month,
                "status": "EVALUATED_COMPLETE_MONTH",
            },
        )

    monkeypatch.setattr(runner, "inspect_checkpoint", invalid_checkpoint)
    monkeypatch.setattr(
        runner,
        "validate_month_checkpoint",
        lambda _path, metadata, _report: metadata["month"],
    )
    with pytest.raises(scorer.C4ScoreError, match="no admitted math selection"):
        scorer.load_checkpoint_report(tmp_path, carry_template=object())


def test_scorer_wraps_checkpoint_inspection_errors(
    monkeypatch, tmp_path: Path
) -> None:
    for month in range(1, 13):
        (tmp_path / f"c4_month{month:02d}_step{month:08d}.npz").touch()

    def invalid_checkpoint(_path):
        raise RuntimeError("planted checkpoint inspection failure")

    monkeypatch.setattr(runner, "inspect_checkpoint", invalid_checkpoint)
    with pytest.raises(
        scorer.C4ScoreError, match="planted checkpoint inspection failure"
    ):
        scorer.load_checkpoint_report(tmp_path, carry_template=object())


def test_in_flight_identity_refuses_non_179_leaf_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / runner.checkpoint_name(1, 2)
    leaf = np.asarray(0.0)
    metadata = {
        "format": runner.CHECKPOINT_FORMAT,
        "input_identity": dict(runner.IN_FLIGHT_44512_INPUT_IDENTITY),
        "leaf_schema": [{
            "name": "carry_00000",
            "shape": list(leaf.shape),
            "dtype": leaf.dtype.str,
        }],
        "treedef": "PyTreeDef(*)",
    }
    np.savez(
        path,
        __metadata_json__=np.asarray(json.dumps(metadata, sort_keys=True)),
        __month_report_json__=np.asarray(json.dumps({})),
        carry_00000=leaf,
    )
    with pytest.raises(RuntimeError, match="in-flight.*179 leaves"):
        runner.inspect_checkpoint(path)


def test_scorer_in_flight_identity_requires_179_leaf_layout(
    monkeypatch, tmp_path: Path
) -> None:
    for month in range(1, 13):
        (tmp_path / f"c4_month{month:02d}_step{month:08d}.npz").touch()

    def one_leaf_checkpoint(path):
        month = int(path.name[8:10])
        return (
            {
                "month": month,
                "completed_kt": month,
                "next_kt": month + 1,
                "reference_root": str(tmp_path),
                "input_identity": dict(runner.IN_FLIGHT_44512_INPUT_IDENTITY),
                "math": MATH,
                "leaf_count": 1,
                "leaf_schema": [{"name": "carry_00000"}],
                "treedef": "PyTreeDef(*)",
            },
            {
                "format": runner.C4_METRIC_FORMAT,
                "month": month,
                "status": "EVALUATED_COMPLETE_MONTH",
            },
        )

    monkeypatch.setattr(runner, "inspect_checkpoint", one_leaf_checkpoint)
    monkeypatch.setattr(
        runner,
        "validate_month_checkpoint",
        lambda _path, metadata, _report: metadata["month"],
    )
    monkeypatch.setattr(runner, "checkpoint_input_identity", lambda _root: {})
    monkeypatch.setattr(runner, "checkpoint_identity_is_scorable", lambda *_args: True)
    with pytest.raises(scorer.C4ScoreError, match="in-flight.*179 leaves"):
        scorer.load_checkpoint_report(tmp_path, carry_template=jnp.asarray(0.0))


def test_real_c4_metrics_evaluator_does_not_clobber_fast_literal_policy() -> None:
    selected = PrecisionPolicy.fp64(transcendentals="native")
    previous = get_policy()
    set_policy(selected)
    try:
        runner.year_metrics.K0MLDEvaluator(REF_C4, precision_policy=selected)
        assert get_policy() == selected
    finally:
        set_policy(previous)


def test_scorer_refuses_input_identity_change_between_months(
    tmp_path: Path, real_carry_template
) -> None:
    reference = _reference(tmp_path / "reference")
    identity = runner.checkpoint_input_identity(reference)
    for month in range(1, 13):
        completed = _empty_month(month)["end_day"] * runner.year_metrics.STEPS_PER_DAY
        month_identity = dict(identity)
        if month == 12:
            month_identity["ice_package_source_sha256"] = "0" * 64
        runner.write_checkpoint(
            tmp_path / runner.checkpoint_name(month, completed),
            _carry(real_carry_template, float(month), completed + 1),
            month=month,
            completed_kt=completed,
            reference_root=reference,
            month_report=_empty_month(month),
            math_mode=MATH,
            input_identity=month_identity,
        )
    with pytest.raises(scorer.C4ScoreError, match="input_identity changed"):
        scorer.load_checkpoint_report(tmp_path)


def test_checkpoint_identity_requires_receipt_and_hashes_ice_package(
    tmp_path: Path,
) -> None:
    reference = _reference(tmp_path / "reference")
    identity = runner.checkpoint_input_identity(reference)
    assert len(identity["ice_package_source_sha256"]) == 64
    (reference / "C_DECK_RECEIPT.json").unlink()
    with pytest.raises(RuntimeError, match="missing required coupled deck receipt"):
        runner.checkpoint_input_identity(reference)


def test_resolved_c4_controls_come_from_coupled_deck() -> None:
    assert runner.resolved_c4_controls(REF_C4) == {
        "nn_it000": 1,
        "nn_itend": 2920,
        "nn_stock": 8,
        "ln_rstart": False,
        "rn_Dt": 10800.0,
        "nn_fsbc": 2,
        "nn_ice": 2,
        "nn_leapy": 0,
        "calendar": "noleap",
        "ice_dimensions": (5, 10, 5),
        "si3_switches": {
            "rn_simin": 0.1,
            "rn_sinew": 0.75,
            "nn_icesal": 4.0,
            "ln_pnd": True,
            "ln_pnd_LEV": True,
            "ln_pnd_TOPO": False,
            "ln_pnd_lids": True,
            "ln_pnd_alb": True,
            "nn_snwfra": 2.0,
            "ln_drgice_imp": True,
        },
    }


def test_coupled_manifest_rechecks_executed_si3_controls(monkeypatch) -> None:
    calls = []

    def verified(root, rung, *, require_resolved_output=False, **_kwargs):
        calls.append((root, rung, require_resolved_output))
        return {"resolved_output_checked": require_resolved_output}

    monkeypatch.setattr(runner.c_ladder_deck, "verify", verified)
    assert runner.coupled_core_manifest(REF_C4).is_file()
    assert calls == [(REF_C4, "C4", True)]


def test_nemo_ice_reader_rejects_wrong_clock_and_fill_values(tmp_path: Path) -> None:
    import netCDF4

    expected_kt = runner.year_metrics.STEPS_PER_DAY
    paths = []
    for rank in (0, 1):
        path = tmp_path / f"ORCA2_{expected_kt:08d}_restart_ice_{rank:04d}.nc"
        paths.append(path)
        with netCDF4.Dataset(path, "w") as dataset:
            dataset.createDimension("time", 1)
            dataset.createDimension("cat", 2)
            dataset.createDimension("y", 148)
            dataset.createDimension("x", 90)
            kt_ice = dataset.createVariable("kt_ice", "i8")
            kt_ice.assignValue(expected_kt + 1)
            for name in ("a_i", "v_i", "v_s"):
                field = dataset.createVariable(
                    name, "f8", ("time", "cat", "y", "x"), fill_value=1.0e20
                )
                field[:] = 0.25
    with pytest.raises(RuntimeError, match="kt_ice .* != restart kt"):
        runner.read_nemo_ice_day(tmp_path, 1)
    for path in paths:
        with netCDF4.Dataset(path, "r+") as dataset:
            dataset.variables["kt_ice"].assignValue(expected_kt)
    with netCDF4.Dataset(paths[0], "r+") as dataset:
        dataset.variables["a_i"][0, 0, 0, 0] = 1.0e20
    with pytest.raises(RuntimeError, match="a_i contains fill/masked values"):
        runner.read_nemo_ice_day(tmp_path, 1)


def test_ice_volume_units_and_equator_belongs_to_southern_hemisphere() -> None:
    fields = {
        "area": np.ones((1, 2), dtype=np.float64),
        "volume": np.ones((1, 2), dtype=np.float64),
    }
    geo = {
        "area_t": np.full((1, 2), 1.0e12, dtype=np.float64),
        "gphit": np.asarray([[1.0, 0.0]], dtype=np.float64),
    }
    rows = runner.ice_day_metrics(fields, fields, geo)
    assert rows["ICE_VOLUME_NH"] == {
        "nemo": 1.0, "candidate": 1.0, "units": "1e3 km3",
    }
    assert rows["ICE_VOLUME_SH"] == {
        "nemo": 1.0, "candidate": 1.0, "units": "1e3 km3",
    }


def test_monthly_ice_metrics_preserve_opposite_sign_daily_error() -> None:
    rows = []
    for candidate in (9.0, 11.0):
        rows.append({
            key: {
                "nemo": 10.0,
                "candidate": candidate,
                "units": "1e6 km2" if "AREA" in key else "1e3 km3",
            }
            for key in runner.ICE_KEYS
        })
    monthly = runner.monthly_ice_metrics(rows)
    for metric in monthly.values():
        assert metric["relative_abs_difference"] == 0.0
        assert metric["mean_daily_relative_abs_difference"] == 0.1


def test_monthly_ice_map_misplacement_uses_monthly_mean_and_exact_hemispheres() -> None:
    shape = (148, 180)
    area_t = np.full(shape, runner.ICE_UNIT_SCALE, dtype=np.float64)
    area_t[0, 1] = 2.0 * runner.ICE_UNIT_SCALE
    area_t[74, 2] = 3.0 * runner.ICE_UNIT_SCALE
    geo = {
        "area_t": area_t,
        "gphit": np.broadcast_to(
            np.linspace(80.0, -80.0, shape[0])[:, None], shape
        ).copy(),
    }
    geo["gphit"][74, 2] = 0.0
    nemo = {
        name: np.full(shape, 10.0, dtype=np.float64)
        for name in ("area", "volume", "snow_volume")
    }
    first = {name: value.copy() for name, value in nemo.items()}
    second = {name: value.copy() for name, value in nemo.items()}
    # Monthly-mean NH errors are +2 and -1 on weights 1 and 2: their
    # hemisphere total cancels, but the weighted map misplacement is 4.
    first["area"][0, 0] += 4.0
    first["area"][0, 1] += 1.0
    second["area"][0, 1] -= 3.0
    # The equator belongs to SH and carries a non-unit area weight.
    first["area"][74, 2] += 1.0
    second["area"][74, 2] += 1.0
    metrics = runner.monthly_ice_map_metrics(
        [first, second], [nemo, nemo], geo
    )
    assert metrics["ICE_MISPLACED_AREA_NH"]["candidate_value"] == 4.0
    assert metrics["ICE_MISPLACED_AREA_NH"][
        "candidate_monthly_mean_hemisphere_total"
    ] == metrics["ICE_MISPLACED_AREA_NH"]["nemo_monthly_mean_hemisphere_total"]
    assert metrics["ICE_MISPLACED_AREA_SH"]["candidate_value"] == 3.0
    assert metrics["SNOW_MISPLACED_VOLUME_NH"]["candidate_value"] == 0.0
    assert metrics["SNOW_MISPLACED_VOLUME_NH"]["verdict_bearing"] is False


def test_daily_map_writer_has_exact_float32_schema_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    shape = (148, 180)
    geo = {
        "gphit": np.zeros(shape),
        "glamt": np.ones(shape),
        "area_t": np.full(shape, 2.0),
        "tmask": np.ones((*shape, 1)),
    }
    geo["area_t"][-1, 117:152] = 0.0
    records = []
    for day in range(1, 32):
        record = {"day": day}
        for field in runner.DAILY_MAP_FIELDS:
            record[f"nemo_{field}"] = np.full(shape, day, dtype=np.float64)
            record[f"candidate_{field}"] = np.full(
                shape, day + 0.5, dtype=np.float64
            )
        records.append(record)
    path = tmp_path / runner.daily_maps_name(1)
    written = runner.write_daily_maps(path, 1, records, geo)
    expected = {
        "day", "gphit", "glamt", "area_t", "wet",
        *(f"{side}_{field}" for field in runner.DAILY_MAP_FIELDS
          for side in ("nemo", "candidate")),
    }
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == expected
        assert all(archive[key].dtype == np.dtype("float32") for key in archive.files)
        assert archive["day"].shape == (31,)
        assert archive["nemo_sst"].shape == (31, *shape)
        assert archive["gphit"].shape == shape
        assert not archive["wet"][-1, 117:152].any()
        assert int((archive["area_t"] == 0.0).sum()) == 35
    assert written["dtype"] == "float32"
    with pytest.raises(RuntimeError, match="refusing to overwrite C4 daily maps"):
        runner.write_daily_maps(path, 1, records, geo)


def test_ice_reader_and_candidate_observer_share_rank_stitch_and_transpose(
    tmp_path: Path,
) -> None:
    import netCDF4

    kt = runner.year_metrics.STEPS_PER_DAY
    stitched = {}
    for field_index, (source, output) in enumerate((
        ("a_i", "area"), ("v_i", "volume"), ("v_s", "snow_volume")
    ), start=1):
        rank_arrays = []
        for rank in (0, 1):
            y, x = np.indices((148, 90))
            rank_arrays.append(field_index + rank * 1000.0 + y + x / 1000.0)
        stitched[output] = np.concatenate(rank_arrays, axis=1)
    for rank in (0, 1):
        path = tmp_path / f"ORCA2_{kt:08d}_restart_ice_{rank:04d}.nc"
        with netCDF4.Dataset(path, "w") as dataset:
            dataset.createDimension("time", 1)
            dataset.createDimension("cat", 2)
            dataset.createDimension("y", 148)
            dataset.createDimension("x", 90)
            dataset.createVariable("kt_ice", "i8").assignValue(kt)
            for source, output in (("a_i", "area"), ("v_i", "volume"), ("v_s", "snow_volume")):
                field = dataset.createVariable(
                    source, "f8", ("time", "cat", "y", "x")
                )
                half = stitched[output][:, rank * 90:(rank + 1) * 90]
                field[0, 0] = half * 0.25
                field[0, 1] = half * 0.75
    nemo = runner.read_nemo_ice_day(tmp_path, 1)
    aggregated = SimpleNamespace(
        at_i=SimpleNamespace(data=stitched["area"].T),
        vt_i=SimpleNamespace(data=stitched["volume"].T),
        vt_s=SimpleNamespace(data=stitched["snow_volume"].T),
    )
    carry = SimpleNamespace(
        ice=SimpleNamespace(ice=SimpleNamespace(aggregated=aggregated))
    )
    candidate = runner.candidate_ice_fields(carry, 0)
    for key in ("area", "volume", "snow_volume"):
        np.testing.assert_array_equal(nemo[key], stitched[key])
        np.testing.assert_array_equal(candidate[key], stitched[key])
    geo = {
        "area_t": np.ones((148, 180)),
        "gphit": np.broadcast_to(np.linspace(1.0, -1.0, 148)[:, None], (148, 180)),
    }
    metrics = runner.monthly_ice_map_metrics([candidate], [nemo], geo)
    assert all(row["candidate_value"] == 0.0 for row in metrics.values())


def test_ice_units_must_match_between_candidate_and_envelope() -> None:
    candidate, envelope, admission = _synthetic_reports()
    candidate["months"][0]["metrics"]["ICE_VOLUME_NH"]["units"] = "km3"
    with pytest.raises(scorer.C4ScoreError, match="candidate units are not 1e3 km3"):
        scorer.score_c4(candidate, envelope, admission)


def test_snow_map_envelope_nemo_total_must_equal_scored_nemo_total() -> None:
    candidate, envelope, admission = _synthetic_reports()
    envelope["months"][4]["metrics"]["SNOW_MISPLACED_VOLUME_SH"][
        "nemo_monthly_mean_hemisphere_total"
    ] = 10.1
    admission = decision188.minimal_coupled_c4_envelope_admission(
        envelope_report=envelope
    )
    with pytest.raises(
        scorer.C4ScoreError, match="envelope and scored NEMO totals differ"
    ):
        scorer.score_c4(candidate, envelope, admission)


def test_cli_exit_one_is_reachable_for_ocean_failure(monkeypatch, tmp_path: Path) -> None:
    envelope = tmp_path / "envelope.json"
    admission = tmp_path / "admission.json"
    envelope.write_text("{}\n", encoding="utf-8")
    admission.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(scorer, "load_checkpoint_report", lambda _path: {})
    monkeypatch.setattr(scorer, "score_c4", lambda *_args, **_kwargs: {"status": "FAIL"})
    assert scorer.main([
        "--checkpoint-dir", str(tmp_path),
        "--envelope-metrics", str(envelope),
        "--envelope-admission", str(admission),
    ]) == 1


def test_cli_exit_zero_is_reachable_for_twelve_month_pass(
    monkeypatch, tmp_path: Path
) -> None:
    envelope = tmp_path / "envelope.json"
    admission = tmp_path / "admission.json"
    envelope.write_text("{}\n", encoding="utf-8")
    admission.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(scorer, "load_checkpoint_report", lambda _path: {})
    monkeypatch.setattr(
        scorer,
        "score_c4",
        lambda *_args, **_kwargs: {"status": "PASS_C4_12_OF_12"},
    )
    assert scorer.main([
        "--checkpoint-dir", str(tmp_path),
        "--envelope-metrics", str(envelope),
        "--envelope-admission", str(admission),
    ]) == 0


def test_only_exact_in_flight_44512_identity_is_score_compatible() -> None:
    current = dict(runner.IN_FLIGHT_44512_INPUT_IDENTITY)
    assert runner.checkpoint_identity_is_scorable(current, {})
    legacy = {key: current[key] for key in (
        "deck_receipt_sha256", "runner_sha256", "coupled_source_sha256",
    )}
    assert not runner.checkpoint_identity_is_scorable(legacy, {})


def test_gpu_is_refused_at_argument_parsing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(
        runner,
        "run_c4",
        lambda *_args, **_kwargs: pytest.fail("run_c4 must not be entered on GPU"),
    )
    with pytest.raises(SystemExit) as raised:
        runner.main([
            "--reference", str(tmp_path / "reference"),
            "--output-dir", str(tmp_path / "output"),
            "--math", MATH,
        ])
    assert raised.value.code == 2


def test_gpu_accepts_the_existing_fast_literal_math(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner.jax, "default_backend", lambda: "gpu")
    seen = {}

    def fake_run(*_args, math_mode, **_kwargs):
        seen["math"] = math_mode
        return {"status": "PROFILE_C4_2_PAIRS_NO_VERDICT", "math": math_mode}

    monkeypatch.setattr(runner, "run_c4", fake_run)
    assert runner.main([
        "--reference", str(tmp_path / "reference"),
        "--output-dir", str(tmp_path / "output"),
        "--math", "fast-literal",
        "--profile-only",
        "--pair-limit", "2",
    ]) == 0
    assert seen == {"math": "fast-literal"}


def test_run_c4_resume_matches_straight_bitwise_on_real_carry_schema(
    monkeypatch, tmp_path: Path, real_carry_template, capsys
) -> None:
    windows = [
        {
            "month": month,
            "label": f"M{month:02d}",
            "start_day": month,
            "end_day": month,
            "available_days": [month],
            "saved_kts": [2 * month],
            "complete_month": True,
        }
        for month in (1, 2)
    ]
    reference = _reference(tmp_path / "reference")
    straight_dir = tmp_path / "straight"
    resumed_dir = tmp_path / "resumed"
    card = SimpleNamespace(
        ocean=SimpleNamespace(dt_s=10800.0),
        ice=SimpleNamespace(state=SimpleNamespace(nn_hls=0)),
    )
    compile_hlo = []
    validated_clocks = []
    core_window = {"from": "the pre-scope load"}

    class FakeInputs:
        def __init__(self, _root, _n_steps, _template, _card, mapped_core):
            assert mapped_core is core_window

        def record(self, kt):
            scalar = jnp.asarray(float(kt), dtype=jnp.float64)
            return scalar, scalar

    def fake_compile(carry, *_args):
        program = jax.jit(lambda entry, *_unused: _pair(entry))
        lowered = program.lower(
            carry,
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        )
        compile_hlo.append(lowered.as_text())
        return lowered.compile(), 0.0, lambda: 1

    def fake_month_report(month, *_args, metric_format, ice_sst_sss_mask_source):
        return {
            **windows[month - 1],
            "format": metric_format,
            "status": "EVALUATED_COMPLETE_MONTH",
            "ice_sst_sss_mask_source": ice_sst_sss_mask_source,
            "metrics": {},
        }

    controls = {
        "nn_itend": 4,
        "rn_Dt": 10800.0,
        "nn_leapy": 0,
        "calendar": "noleap",
        "ice_dimensions": (5, 10, 5),
    }
    cold = _carry(real_carry_template, 1.0, 1)
    monkeypatch.setattr(runner, "TOTAL_PAIRS", 2)
    monkeypatch.setattr(runner.year_metrics, "STEPS_PER_DAY", 2)
    monkeypatch.setattr(
        runner.year_metrics, "calendar_month_day_ranges", lambda: copy.deepcopy(windows)
    )
    monkeypatch.setattr(runner, "resolved_c4_controls", lambda _root: controls)
    monkeypatch.setattr(runner, "coupled_core_manifest", lambda root: root / "manifest")
    monkeypatch.setattr(
        runner.year_driver, "load_core_window_for_steps", lambda *_args: core_window
    )
    monkeypatch.setattr(
        runner.c_ladder_scorer,
        "_c2_cold_start",
        lambda *_args, **_kwargs: (cold, (jnp.asarray(0.0),), (), card, object()),
    )
    monkeypatch.setattr(runner, "C4InputReader", FakeInputs)
    monkeypatch.setattr(runner, "compile_pair", fake_compile)

    def validate_sponge_steps(sponge, first_kt):
        validated_clocks.append((tuple(int(np.asarray(x)) for x in sponge), first_kt))

    monkeypatch.setattr(
        runner.c_ladder_scorer, "_validate_sponge_steps", validate_sponge_steps
    )
    monkeypatch.setattr(runner.year_metrics.pilot_metrics, "static_geometry", lambda _r: {})
    monkeypatch.setattr(
        runner.year_metrics, "K0MLDEvaluator", lambda _r, **_kwargs: object()
    )
    monkeypatch.setattr(
        runner.r340, "read_decision171_cover", lambda _p: np.zeros((148, 180))
    )
    monkeypatch.setattr(runner.ladder, "_candidate_fields", lambda _o: {})
    monkeypatch.setattr(runner.year_metrics.pilot_metrics, "read_nemo_day", lambda *_a: {})
    monkeypatch.setattr(
        runner.year_metrics.pilot_metrics, "day_metrics", lambda *_a: ({}, {})
    )
    monkeypatch.setattr(runner.year_metrics, "_augment_day_single_arm_stats", lambda *_a: None)
    monkeypatch.setattr(runner, "candidate_ice_fields", lambda *_a: {})
    monkeypatch.setattr(runner, "read_nemo_ice_day", lambda *_a: {})
    monkeypatch.setattr(runner, "ice_day_metrics", lambda *_a: {})
    monkeypatch.setattr(runner, "daily_map_record", lambda *_a: {})

    def fake_write_daily_maps(path, month, *_args):
        path.write_bytes(b"synthetic daily maps")
        return {"path": path.name, "month": month}

    monkeypatch.setattr(runner, "write_daily_maps", fake_write_daily_maps)
    monkeypatch.setattr(runner, "build_month_report", fake_month_report)

    straight = runner.run_c4(reference, straight_dir, math_mode=MATH)
    assert straight["status"] == "PASS_C4_RUN_2_CHECKPOINTS"
    resumed_dir.mkdir()
    first_name = runner.checkpoint_name(1, 2)
    shutil.copy2(straight_dir / first_name, resumed_dir / first_name)
    first_maps = runner.daily_maps_name(1)
    shutil.copy2(straight_dir / first_maps, resumed_dir / first_maps)
    assert runner.main([
        "--reference", str(reference),
        "--output-dir", str(resumed_dir),
        "--math", MATH,
        "--resume", str(resumed_dir / first_name),
    ]) == 0
    capsys.readouterr()

    straight_final, _, straight_report = runner.restore_checkpoint(
        straight_dir / runner.checkpoint_name(2, 4), cold, reference,
        math_mode=MATH,
    )
    resumed_final, _, _ = runner.restore_checkpoint(
        resumed_dir / runner.checkpoint_name(2, 4), cold, reference,
        math_mode=MATH,
    )
    _assert_tree_bits_equal(resumed_final, straight_final)
    assert straight_report["ice_sst_sss_mask_source"] == "Decision-188 ice_cover_clim.nc"
    assert len(compile_hlo) == 2
    assert compile_hlo[0] == compile_hlo[1]
    assert validated_clocks == [((1, 2), 1), ((3, 4), 3), ((3, 4), 3)]


def test_compile_pair_validates_entry_sponge_clock(
    monkeypatch, real_carry_template
) -> None:
    validated = []
    carry = _carry(real_carry_template, 1.0, 1)

    def validate(sponge, first_kt):
        validated.append((tuple(int(np.asarray(x)) for x in sponge), first_kt))

    def fake_pair(entry, *_args, **_kwargs):
        return entry, ()

    monkeypatch.setattr(runner.c_ladder_scorer, "_validate_sponge_steps", validate)
    monkeypatch.setattr(bulk, "nemo_orca2_si3_coupled_pair", fake_pair)
    runner.compile_pair(
        carry,
        jnp.asarray(0.0),
        jnp.asarray(0.0),
        jnp.asarray(1),
        jnp.asarray(2),
        object(),
        object(),
    )
    assert validated == [((1, 2), 1)]


def test_advance_pairs_validates_each_carried_sponge_clock(
    monkeypatch, real_carry_template
) -> None:
    validated = []
    carry = _carry(real_carry_template, 1.0, 1)

    def validate(sponge, first_kt):
        validated.append((tuple(int(np.asarray(x)) for x in sponge), first_kt))

    monkeypatch.setattr(runner.c_ladder_scorer, "_validate_sponge_steps", validate)
    advanced, _timings = runner._advance_pairs(
        lambda entry, *_args: _pair(entry),
        carry,
        (jnp.asarray(0.0), jnp.asarray(0.0)),
        (jnp.asarray(1), jnp.asarray(2)),
        0,
        1,
    )
    assert int(np.asarray(advanced.kt)) == 3
    assert validated == [((1, 2), 1)]


def test_run_c4_regrids_core_before_the_math_scope(monkeypatch, tmp_path: Path) -> None:
    reference = _reference(tmp_path / "reference")
    core_window = {"from": "the pre-scope load"}
    loads = []
    runs = []

    def load(root, manifest, n_steps):
        loads.append((root, manifest, n_steps, current_numerics()))
        return core_window

    def run(root, output_dir, **kwargs):
        runs.append((root, kwargs, current_numerics()))
        return {"status": "stub"}

    monkeypatch.setattr(runner, "resolved_c4_controls", lambda _root: {"rn_Dt": 10800.0})
    monkeypatch.setattr(runner, "coupled_core_manifest", lambda root: root / "manifest")
    monkeypatch.setattr(runner.year_driver, "load_core_window_for_steps", load)
    monkeypatch.setattr(runner, "_run_c4", run)
    assert runner.run_c4(
        reference, tmp_path / "out", math_mode="nemo-fast", profile_only=True, pair_limit=1
    ) == {"status": "stub"}
    root = reference.resolve()
    assert loads == [(root, root / "manifest", 2, None)]
    assert len(runs) == 1
    assert runs[0][0] == root and runs[0][2] == "nemo_fast"
    assert runs[0][1]["mapped_core"] is core_window
    assert runs[0][1]["n_steps"] == 2


def test_c4_input_reader_keeps_the_given_core_window(monkeypatch, tmp_path: Path) -> None:
    def no_load(*_args):
        raise AssertionError("the reader must not regrid CORE itself")

    monkeypatch.setattr(runner.year_driver, "load_core_window_for_steps", no_load)
    monkeypatch.setattr(runner.year_driver, "_load_monthly_12", lambda *_args: None)
    mask = SimpleNamespace(data=np.ones((2, 3)))
    card = SimpleNamespace(ocean=SimpleNamespace(recipe=SimpleNamespace(
        initial_state=SimpleNamespace(land_mask=mask),
        z_coord=SimpleNamespace(is_active=np.ones((2, 2, 3))),
    )))
    core_window = {"from": "the pre-scope load"}
    inputs = runner.C4InputReader(tmp_path, 2, object(), card, core_window)
    assert inputs.mapped_core is core_window
