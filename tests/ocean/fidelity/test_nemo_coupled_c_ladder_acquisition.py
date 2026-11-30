"""Direct controls for every coupled C-ladder acquisition artifact."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.core.numerics_mode import current_numerics
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ice.si3_finalize import SI3StressInputs, si3_ice_update_tau
from legoesm.ice.si3_orca2_state import SI3ORCA2StateConfig
from legoesm.ocean.forcing.nemo_surface import NemoSurfaceMeans, nemo_sbc_ssm_step

REPO = Path(__file__).resolve().parents[3]
ACQ = REPO / "scripts/validate/ocean_fidelity/testcases/nemo_coupled_c_ladder_acquisition"
REAL = Path(
    "/home/dbalwada/oracle-builds/nemo5/nemo_5.0.2/cfgs/ORCA2_ORCA1ICE_OMIP_L4_R5FULLENTRY/BLD/ppsrc/nemo"
)
COUPLED_RECORD = Path(
    "/data/abyssal/dbalwada/nemo-testcases-l2/phase3/orca2_rounds/round5/"
    "acquisition/orca1ice_surface_entry_every_step_a_np2"
)
SAS_RECORD = Path(
    "/data/abyssal/dbalwada/nemo-testcases-l2/phase3/si3_rounds/round29/"
    "oracle_o17_full_step/record_100step"
)


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


preflight = _module("c_ladder_preflight", ACQ / "preflight.py")
deck = _module("c_ladder_deck", ACQ / "deck.py")
scorer = _module("c_ladder_scorer", ACQ / "scorer.py")
link_objects = _module("c_ladder_link_objects", ACQ / "link_objects.py")


def test_real_candidates_and_live_coupled_call_order() -> None:
    report = preflight.source_contract(preflight.NEMO_DEFAULT)
    assert report["status"] == "PASS_COUPLED_C_SOURCE_CONTRACT"
    coupled = report["candidates"][preflight.COUPLED]
    assert coupled["driver"] == "stp_RK3"
    assert coupled["key_si3"] and not coupled["key_top"]
    assert coupled["nn_fsbc"] == 2 and coupled["nn_ice"] == 2
    assert report["call_order"]["ice_stp"][-1] == "ice_update_tau-every-ocean-step"


@pytest.mark.parametrize(
    "plant",
    ("drop-sbc-ssm", "swap-flux-update", "pretend-mlf", "old-unconditional-layout"),
)
def test_source_contract_plants_fail(plant: str) -> None:
    with pytest.raises(preflight.ContractError):
        preflight.source_contract(preflight.NEMO_DEFAULT, plant)


def test_surface_mean_both_parities_and_numeric_plant(tmp_path: Path) -> None:
    instant = np.arange(6, dtype=np.float64).reshape(2, 3) + 1.0
    zero = jnp.zeros_like(jnp.asarray(instant))
    prior = NemoSurfaceMeans(*(zero for _ in range(7)))
    first = nemo_sbc_ssm_step(
        prior,
        kt=1,
        nit000=1,
        forcing_stride=2,
        restart_means_present=False,
        use_conservative_temperature=False,
        remove_inverse_barometer=False,
        u_before=instant,
        v_before=instant + 1,
        temperature_now=instant + 2,
        salinity_now=instant + 3,
        ssh_now=instant + 4,
        ssh_inverse_barometer=zero,
        e3t_reference=instant + 5,
        r3t_now=zero,
        surface_mask=jnp.ones_like(zero),
        shortwave_fraction_top=instant + 6,
    )
    np.testing.assert_array_equal(np.asarray(first.ssu).view(np.uint64), instant.view(np.uint64))
    second = nemo_sbc_ssm_step(
        first,
        kt=2,
        nit000=1,
        forcing_stride=2,
        restart_means_present=False,
        use_conservative_temperature=False,
        remove_inverse_barometer=False,
        u_before=instant * 2,
        v_before=instant * 2,
        temperature_now=instant * 2,
        salinity_now=instant * 2,
        ssh_now=instant * 2,
        ssh_inverse_barometer=zero,
        e3t_reference=instant * 2,
        r3t_now=zero,
        surface_mask=jnp.ones_like(zero),
        shortwave_fraction_top=instant * 2,
    )
    np.testing.assert_array_equal(
        np.asarray(second.ssu).view(np.uint64), (instant * 2).view(np.uint64)
    )
    with pytest.raises(ValueError, match="not 0 ULP"):
        scorer.self_test("numeric", tmp_path)


def test_tau_cadence_reuses_production_api(tmp_path: Path) -> None:
    full = jnp.ones((6, 6), dtype=jnp.float64)
    interior = jnp.ones((2, 2), dtype=jnp.float64)
    inputs = SI3StressInputs(
        full,
        full,
        full,
        full,
        full * 2,
        full * 2,
        full,
        full,
        full,
        full * 0.5,
        full * 3,
        full * 4,
        full * 7,
        interior * 8,
        interior * 9,
        interior * 10,
    )
    cfg = SI3ORCA2StateConfig.for_orca2_sas_ice(nn_hls=2, nn_fsbc=2)
    assert {"nn_fsbc", "kt"} <= set(inspect.signature(si3_ice_update_tau).parameters)
    off = scorer._nemo_cadenced_tau_step(
        inputs, config=cfg, ln_drgice_imp=False, nn_fsbc=2, kt=2
    )
    np.testing.assert_array_equal(off.tmod_io, inputs.tmod_io)
    np.testing.assert_array_equal(off.taum, inputs.taum)
    np.testing.assert_array_equal(off.utau_oce, inputs.utau_oce)
    on = scorer._nemo_cadenced_tau_step(
        inputs, config=cfg, ln_drgice_imp=False, nn_fsbc=2, kt=1
    )
    assert not np.array_equal(on.tmod_io, inputs.tmod_io)
    with pytest.raises(ValueError, match="parity"):
        scorer.self_test("wrong-parity", tmp_path)


def test_coupled_namelist_reads_executed_drag_arm_and_rejects_ambiguity(
    tmp_path: Path,
) -> None:
    historical = scorer._coupled_resolved_namelist(COUPLED_RECORD)
    assert tuple(historical[name] for name in ("jpl", "nlay_i", "nlay_s")) == (1, 3, 3)

    run = tmp_path / "REC_C3"
    run.mkdir()
    (run / "output.namelist.ice").write_bytes((SAS_RECORD / "output.namelist.ice").read_bytes())
    (run / "ocean.output").write_text("implicit ice-ocean drag ln_drgice_imp = T\n")
    resolved = scorer._coupled_resolved_namelist(run)
    assert resolved["ln_drgice_imp"] is True
    assert tuple(resolved[name] for name in ("jpl", "nlay_i", "nlay_s")) == (5, 10, 5)

    (run / "ocean.output").write_text(
        "implicit ice-ocean drag ln_drgice_imp = T\nimplicit ice-ocean drag ln_drgice_imp = F\n"
    )
    with pytest.raises(ValueError, match="does not resolve one executed"):
        scorer._coupled_resolved_namelist(run)


def test_c1_dimensions_come_from_ice5_run(tmp_path: Path) -> None:
    dimensions_parameter = inspect.signature(scorer.read_record_verified).parameters[
        "expected_ice_dimensions"
    ]
    assert dimensions_parameter.default is inspect.Parameter.empty

    run = tmp_path / "REC_C3"
    run.mkdir()
    (run / "output.namelist.ice").write_bytes((SAS_RECORD / "output.namelist.ice").read_bytes())
    (run / "ocean.output").write_text("implicit ice-ocean drag ln_drgice_imp = T\n")
    resolved = scorer._coupled_resolved_namelist(run)
    dimensions = tuple(int(resolved[name]) for name in ("jpl", "nlay_i", "nlay_s"))
    assert dimensions == (5, 10, 5)
    record_path = SAS_RECORD / "o8_o16_master_records" / scorer.record_name(15, 1, 0, 0)
    record = scorer.read_record_verified(
        record_path,
        expected_ice_dimensions=dimensions,
    )
    assert tuple(record["meta"][name] for name in ("jpl", "nlay_i", "nlay_s")) == dimensions
    with pytest.raises(
        ValueError,
        match=r"record ice dimensions \(5, 10, 5\) != expected \(1, 3, 3\)",
    ):
        scorer.read_record_verified(
            record_path,
            expected_ice_dimensions=(1, 3, 3),
        )

    private = scorer.read_o17_record(
        SAS_RECORD
        / "o17_master_records/o17_kind34_tau_private_step0001_rank0000.bin"
    )
    assert tuple(private["meta"][name] for name in ("jpl", "nlay_i", "nlay_s")) == dimensions
    cfg = scorer._late_config(
        resolved,
        record["scalars"],
        ice_dimensions=dimensions,
        nn_hls=2,
    )
    assert (cfg.jpl, cfg.nlay_i, cfg.nlay_s) == dimensions


def test_scorer_refuses_non_ice5_evidence_before_scoring(tmp_path: Path) -> None:
    run = tmp_path / "REC_C3"
    run.mkdir()
    (run / "output.namelist.ice").write_bytes(
        (COUPLED_RECORD / "output.namelist.ice").read_bytes()
    )
    (run / "ocean.output").write_text("implicit ice-ocean drag ln_drgice_imp = T\n")
    with pytest.raises(
        ValueError,
        match=r"resolved ice dimensions \(1, 3, 3\) are inadmissible; expected ICE5 \(5, 10, 5\)",
    ):
        scorer._admitted_resolved_namelist(tmp_path)


@pytest.mark.parametrize(
    ("math_mode", "transcendentals"),
    (("libm-cpu", "libm"), ("fast-literal", "native")),
)
def test_c_scorers_select_requested_math_before_scoring(
    monkeypatch, tmp_path: Path, math_mode: str, transcendentals: str
) -> None:
    selected = []
    monkeypatch.setattr(scorer, "set_policy", selected.append)
    with pytest.raises(ValueError, match="no C0 entry records"):
        scorer.score_c0(tmp_path, math_mode=math_mode)
    assert selected[-1].compute == jnp.float64
    assert selected[-1].transcendentals == transcendentals

    def stop_after_policy(_run):
        raise RuntimeError("stop after precision policy")

    monkeypatch.setattr(scorer, "_coupled_resolved_namelist", stop_after_policy)
    with pytest.raises(RuntimeError, match="stop after precision policy"):
        scorer.score_c1(tmp_path, math_mode=math_mode)
    assert selected[-1].compute == jnp.float64
    assert selected[-1].transcendentals == transcendentals


def test_c2_cold_start_restores_global_policy() -> None:
    previous = get_policy()
    selected = PrecisionPolicy.fp64(transcendentals="native")
    set_policy(selected)
    try:
        carry, _forcing, _sponge, _card, _model = scorer._c2_cold_start(
            Path(
                "/data/abyssal/dbalwada/nemo-testcases-l2/phase3/si3_rounds/"
                "round31/oracle_coupled_c_ladder/REC_C2"
            ),
            n_steps=2,
            math_mode="libm-cpu",
        )
        assert int(np.asarray(carry.kt)) == 1
        assert get_policy() == selected
    finally:
        set_policy(previous)


def test_c1_uses_versioned_reader_and_scores_only_mpi_shard_interior() -> None:
    source = inspect.getsource(scorer.score_c1)
    assert "read_master_record" not in source
    assert source.count("read_record_verified") == 5
    assert "full_orca2=False" in source

    full = np.arange(42, dtype=np.float64).reshape(6, 7)
    interior = np.arange(6, dtype=np.float64).reshape(2, 3)
    record = {
        "meta": {
            "jpi": 6,
            "jpj": 7,
            "ntsi": 3,
            "ntei": 4,
            "ntsj": 3,
            "ntej": 5,
        },
        "fields": {"full": full, "interior": interior},
    }
    cropped = scorer._interior_master_fields(record)
    np.testing.assert_array_equal(cropped["full"], full[2:4, 2:5])
    np.testing.assert_array_equal(cropped["interior"], interior)


def test_schema_overlays_writer_prereg_and_truncation(tmp_path: Path) -> None:
    schema = json.loads((ACQ / "record_schema.json").read_text())
    overlays = json.loads((ACQ / "namelist_overlays.json").read_text())
    assert schema["magic"] == "CLAD0001" and set(schema["kinds"]) == set("123456")
    assert overlays["C4"]["nn_stock"] == 8 and overlays["C4"]["expected_restart_shards"] == 1460
    assert sum(
        len(rows)
        for groups in overlays["ice_overlay"].values()
        for rows in groups.values()
    ) == 39
    assert sum(len(rows) for rows in overlays["ice_retained_pending"].values()) == 9
    writer = (ACQ / "c_ladder_writer.F90").read_text()
    assert "PUBLIC :: c_record_ssm, c_record_sbc, c_record_step" in writer
    assert "have_ssh_ib=ALLOCATED(ssh_ib)" in writer
    assert "19+MERGE(1,0,have_ssh_ib)" in writer
    assert "IF(have_ssh_ib) WRITE(u) ssh_ib" in writer
    for required in ("e3t_3d", "r3t", "fraqsr_1lev", "ssh_m", "e3t_m", "fwfice", "utauU", "vtauV"):
        assert f"ALLOCATED({required})" in writer
    assert "INTENT(out)" not in "\n".join(
        line for line in writer.splitlines() if "c_record_" in line
    )
    prereg = (REPO / "docs/ocean/fidelity/PREREG_nemo_coupled_c_ladder_acquisition.md").read_text()
    assert "NOT_YET_SCORABLE_NO_COMPOSED_LEGOESM_COUPLED_STEP" in prereg
    assert "CONFIRM" in prereg and "REFUTE" in prereg
    with pytest.raises(ValueError, match="truncated"):
        scorer.self_test("truncation", tmp_path)


def test_kind1_layout_follows_inverse_barometer_flag_and_old_layout_is_refused(
    tmp_path: Path,
) -> None:
    report = scorer.self_test(None, tmp_path)
    assert report["kind1_ln_apr_dyn_off"] == "PASS_19_FIELDS_NO_SSH"
    assert report["old_unconditional_kind1_plant"].startswith("REFUSED:")
    record = scorer.read_c_record(tmp_path / "c_kind1_step0001_rank0000.bin")
    assert record["nfields"] == 19
    assert record["fields"]["remove_inverse_barometer"] == 0
    assert "ssh_inverse_barometer" not in record["fields"]
    flag_on = tmp_path / "kind1_inverse_barometer_on.bin"
    scorer._write_stub_kind1_record(
        flag_on, remove_inverse_barometer=1, old_unconditional_layout=False
    )
    flag_on_record = scorer.read_c_record(flag_on)
    assert flag_on_record["nfields"] == 20
    assert flag_on_record["fields"]["remove_inverse_barometer"] == 1
    assert "ssh_inverse_barometer" in flag_on_record["fields"]
    assert (tmp_path / "old_unconditional_kind1.bin").stat().st_size == (
        tmp_path / "c_kind1_step0001_rank0000.bin"
    ).stat().st_size
    with pytest.raises(ValueError, match="remove_inverse_barometer=0 requires nfields=19") as exc:
        scorer.read_c_record(tmp_path / "old_unconditional_kind1.bin")
    assert "PLANT-FIRED" not in str(exc.value)

    valid = (tmp_path / "c_kind1_step0001_rank0000.bin").read_bytes()
    truncated = tmp_path / "truncated_payload.bin"
    truncated.write_bytes(valid[:-1])
    with pytest.raises(ValueError, match="truncated C record payload"):
        scorer.read_c_record(truncated)
    trailing = tmp_path / "trailing_payload.bin"
    trailing.write_bytes(valid + b"\x00")
    with pytest.raises(ValueError, match="trailing C record bytes"):
        scorer.read_c_record(trailing)


def test_reader_parses_fixed_kinds_with_full_reduced_and_vertical_shapes(tmp_path: Path) -> None:
    jpi, jpj, jpk, jpts = 6, 7, 3, 2
    layouts = {
        2: [(name, (jpi, jpj)) for name in ("ssu", "ssv", "sst", "sss", "ssh", "e3t", "frq")],
        3: [(name, (jpi, jpj)) for name in ("ssu", "ssv", "sst", "sss", "ssh", "e3t", "frq")],
        4: [
            ("utau", (jpi, jpj)),
            ("vtau", (jpi, jpj)),
            ("taum", (jpi - 4, jpj - 4)),
            ("utauU", (jpi, jpj)),
            ("vtauV", (jpi, jpj)),
            ("qsr", (jpi - 4, jpj - 4)),
            ("qns", (jpi - 4, jpj - 4)),
            ("emp", (jpi, jpj)),
            ("sfx", (jpi - 4, jpj - 4)),
            ("fr_i", (jpi, jpj)),
            ("fwfice", (jpi - 4, jpj - 4)),
            ("tmask", (jpi, jpj)),
            ("umask", (jpi, jpj)),
            ("vmask", (jpi, jpj)),
        ],
        5: [
            ("ts", (jpi, jpj, jpk, jpts)),
            ("uu", (jpi, jpj, jpk)),
            ("vv", (jpi, jpj, jpk)),
            ("ssh", (jpi, jpj)),
        ],
        6: [
            ("ts", (jpi, jpj, jpk, jpts)),
            ("uu", (jpi, jpj, jpk)),
            ("vv", (jpi, jpj, jpk)),
            ("ssh", (jpi, jpj)),
        ],
    }
    for kind, fields in layouts.items():
        path = tmp_path / f"kind{kind}.bin"
        header = scorer.MAGIC + struct.pack(
            "<12i", 1, kind, 1, 1, 1, 0, jpi, jpj, jpk, jpts, 64, len(fields)
        )
        payload = b"".join(np.zeros(shape, dtype="<f8").tobytes(order="F") for _, shape in fields)
        path.write_bytes(header + payload)
        record = scorer.read_c_record(path)
        assert {name: value.shape for name, value in record["fields"].items()} == dict(fields)


def test_scorer_main_reads_c0_from_staged_rec_c3(monkeypatch, tmp_path: Path) -> None:
    seen = {}

    def fake_c0(path, **_kwargs):
        seen["c0"] = path
        return {"status": "PASS"}

    monkeypatch.setattr(scorer, "score_c0", fake_c0)
    monkeypatch.setattr(scorer, "score_c1", lambda *_args, **_kwargs: {"status": "PASS"})
    monkeypatch.setattr(
        scorer, "run_c2_compiled", lambda *_args, **_kwargs: {"status": "PASS_C2_0_ULP_WET"}
    )
    monkeypatch.setattr(
        scorer,
        "_admitted_resolved_namelist",
        lambda _evidence: {"jpl": 5, "nlay_i": 10, "nlay_s": 5},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer.py", "--evidence", str(tmp_path), "--ppsrc", str(tmp_path / "ppsrc"),
         "--mode", "C0-C2", "--math", "libm-cpu"],
    )
    assert scorer.main() == 0
    assert seen["c0"] == tmp_path / "REC_C3/c_ladder_records"


def test_scorer_main_returns_nonzero_on_c2_failure(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(scorer, "score_c0", lambda *_a, **_k: {"status": "PASS"})
    monkeypatch.setattr(scorer, "score_c1", lambda *_a, **_k: {"status": "PASS"})
    monkeypatch.setattr(
        scorer,
        "run_c2_compiled",
        lambda *_a, **_k: {"status": "FAIL_C2 kind=3 planted"},
    )
    monkeypatch.setattr(
        scorer,
        "_admitted_resolved_namelist",
        lambda _evidence: {"jpl": 5, "nlay_i": 10, "nlay_s": 5},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer.py", "--evidence", str(tmp_path), "--ppsrc", str(tmp_path / "ppsrc"),
         "--mode", "C0-C2", "--math", "libm-cpu"],
    )
    assert scorer.main() == 2


def test_scorer_main_returns_nonzero_on_c3_failure(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        scorer,
        "run_c3_compiled",
        lambda *_a, **_k: {"status": "FAIL_C3 step=99 kind=1 planted"},
    )
    monkeypatch.setattr(
        scorer,
        "_admitted_resolved_namelist",
        lambda _evidence: {"jpl": 5, "nlay_i": 10, "nlay_s": 5},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scorer.py", "--evidence", str(tmp_path),
            "--ppsrc", str(tmp_path / "ppsrc"), "--mode", "C3",
            "--math", "libm-cpu",
        ],
    )
    assert scorer.main() == 2


@pytest.mark.parametrize("unit", ("stprk3", "sbcssm", "sbcmod", "icestp", "iceupdate"))
def test_each_observer_patch_applies_to_real_ppsrc(tmp_path: Path, unit: str) -> None:
    target = tmp_path / f"{unit}.f90"
    target.write_bytes((REAL / f"{unit}.f90").read_bytes())
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", str(target), str(ACQ / f"{unit}_c.patch")],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls = [
        line
        for line in target.read_text().splitlines()
        if "CALL c_record_" in line or "CALL o8o16_" in line
    ]
    assert calls and all("=" not in line for line in calls)


def test_exact_overlays_and_shell_control_flow(tmp_path: Path) -> None:
    source = Path(deck.OVERLAYS["source_deck"])
    text = (source / "namelist_cfg").read_text()
    for rung, expected in (("C2", (2, 2)), ("C3", (100, 100)), ("C4", (2920, 8))):
        rendered = deck._replace(
            deck._replace(text, "nn_itend", expected[0]), "nn_stock", expected[1]
        )
        assert deck._last_int(rendered, "nn_itend") == expected[0]
        assert deck._last_int(rendered, "nn_stock") == expected[1]
    report = deck.stage(source, tmp_path / "ice5", "C3")
    assert report["status"] == "PASS_EXACT_R339_R5_DECK_ICE5"
    assert report["ice_dimensions"] == [5, 10, 5]
    assert report["ice_overlay_rows"] == 39
    assert report["ice_retained_pending_rows"] == 9
    executed = tmp_path / "ice5" / "output.namelist.ice"
    executed.write_bytes((COUPLED_RECORD / "output.namelist.ice").read_bytes())
    deck._apply_ice_overlay(executed)
    executed_report = deck.verify(
        tmp_path / "ice5", "C3", require_resolved_output=True
    )
    assert executed_report["resolved_output_checked"] is True
    with pytest.raises(ValueError, match="staged ICE5 resolution"):
        deck.stage(source, tmp_path / "drop", "C3", plant="drop-ice-overlay")
    changed_sas = tmp_path / "changed.output.namelist.ice"
    changed_sas.write_bytes(
        (SAS_RECORD / "output.namelist.ice")
        .read_bytes()
        .replace(b"RN_KAPPA_I=  1", b"RN_KAPPA_I=  2", 1)
    )
    with pytest.raises(ValueError, match="differs from SAS ICE5 outside"):
        deck.stage(source, tmp_path / "changed", "C3", sas_reference=changed_sas)
    for shell in (ACQ / "run.sh", ACQ / "c_profile.sh"):
        subprocess.run(["bash", "-n", str(shell)], check=True, timeout=30)
    profile = (ACQ / "c_profile.sh").read_text()
    assert "C_LADDER_OPERATOR_ACK" in profile
    assert "RUN_FRESH_R5_REF_REC_C2_2_C3_100_C4_2920_DAILY_NP2_ICE5" in profile
    assert "readonly C_ACK=RUN_FRESH_R5_REF_REC_C2_2_C3_100_C4_2920_DAILY_NP2\n" not in profile
    assert "STUB_REACHED_EXACT_NEMO_START" in profile
    assert "c_legacy_observer_gate" in profile
    assert "for unit in $C_OBSERVER_UNITS" in profile
    assert "mpirun -np 2" in profile and "makenemo" not in profile
    objects = link_objects.active_objects(
        Path(
            "/home/dbalwada/oracle-builds/nemo5/nemo_5.0.2/cfgs/ORCA2_ORCA1ICE_OMIP_L4_R5FULLENTRY/BLD/Makefile"
        )
    )
    assert "nemo.o" in objects and "stprk3.o" in objects and "trcopt.o" not in objects


def test_real_run_refuses_noncanonical_evidence_path(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_path)
    proc = subprocess.run(
        [str(ACQ / "run.sh"), "--run", str(tmp_path / "evidence")],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 64
    assert "evidence must be under /data/abyssal" in proc.stderr
    launcher = (ACQ / "run.sh").read_text()
    assert "phase3/si3_rounds/round31" in launcher
    assert "scratch_root/c_ladder_acquisitions" not in launcher


def test_bounded_master_preflight_exercises_exact_run_stub(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.update(
        {
            "TMPDIR": str(tmp_path),
            "CUDA_VISIBLE_DEVICES": "",
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_X64": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    proc = subprocess.run(
        [str(ACQ / "run.sh"), "--preflight-only"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert "PREFLIGHT_OK: exact --run stub reached C2 REF NEMO start" in proc.stdout
    assert (
        "PASS_C_MASTER_PLANTS_SOURCE_NUMERIC_PASSIVITY_TRUNCATION_PARITY_DISK_RAM_RETENTION"
        in proc.stdout
    )


def test_scorer_main_requires_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer.py", "--evidence", str(tmp_path), "--ppsrc", str(tmp_path / "ppsrc"),
         "--math", "libm-cpu"],
    )
    with pytest.raises(SystemExit) as raised:
        scorer.main()
    assert raised.value.code == 2


def test_scorer_main_requires_math(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer.py", "--evidence", str(tmp_path),
         "--ppsrc", str(tmp_path / "ppsrc"), "--mode", "C0-C2"],
    )
    with pytest.raises(SystemExit) as raised:
        scorer.main()
    assert raised.value.code == 2


@pytest.mark.parametrize("math_mode", ("fast-literal", "nemo-fast"))
def test_scorer_main_refuses_fast_literal_under_c0_c2_exactness_bar(
    monkeypatch, tmp_path: Path, capsys, math_mode: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer.py", "--evidence", str(tmp_path),
         "--ppsrc", str(tmp_path / "ppsrc"), "--mode", "C0-C2",
         "--math", math_mode],
    )
    with pytest.raises(SystemExit) as raised:
        scorer.main()
    assert raised.value.code == 2
    assert "C1 alb_ice is not 0 ULP; the exactness bar is unchanged" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("math_mode", "numerics"),
    (("libm-cpu", None), ("fast-literal", None), ("nemo-fast", "nemo_fast")),
)
def test_coupled_math_scope_holds_only_nemo_fast_open(
    math_mode: str, numerics: str | None
) -> None:
    saved = get_policy()
    # Start from fp32 so each arm's own switch to fp64 is observable.
    set_policy(PrecisionPolicy())
    try:
        with scorer.coupled_math_scope(math_mode):
            assert current_numerics() == numerics
            assert get_policy() == PrecisionPolicy.fp64(
                transcendentals="libm" if math_mode == "libm-cpu" else "native"
            )
        assert current_numerics() is None
        assert get_policy() == PrecisionPolicy()
    finally:
        set_policy(saved)


def test_c_scorers_refuse_nemo_fast_outside_its_scope(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="built for numerics mode 'nemo_fast'"):
        scorer.score_c0(tmp_path, math_mode="nemo-fast")
    with pytest.raises(RuntimeError, match="built for numerics mode 'nemo_fast'"):
        scorer.score_c1(tmp_path, math_mode="nemo-fast")


def test_c2_cold_start_stamps_the_nemo_fast_card() -> None:
    *_, card, _model = scorer._c2_cold_start(
        Path(
            "/data/abyssal/dbalwada/nemo-testcases-l2/phase3/si3_rounds/"
            "round31/oracle_coupled_c_ladder/REC_C2"
        ),
        n_steps=2,
        math_mode="nemo-fast",
    )
    assert card.numerics == "nemo_fast"
    assert card.ocean.transcendentals == "native"
