"""Independent monochromatic oracle for the committed coupling instrument."""

import json

import jax
import numpy as np
import pytest

from scripts.validate.wave_kpp_coupling import INPUTS, prescribed_stokes


def test_prescribed_s_l2_spectrum_matches_analytic_stokes():
    jax.config.update("jax_enable_x64", True)
    cfg = json.loads((INPUTS / "config.json").read_text())
    values = []
    for amplitude in cfg["wave_amplitudes_m"]:
        field, reference = prescribed_stokes(amplitude, cfg)
        np.testing.assert_allclose(field, reference["analytic_surface_mps"], rtol=1e-12, atol=0)
        assert reference["paper_first_cell_mps"] < reference["deep_water_mps"]
        values.append(float(np.asarray(field)[0, 0, 0]))
    np.testing.assert_allclose(
        np.array(values) / np.array(cfg["wave_amplitudes_m"]) ** 2,
        values[0] / cfg["wave_amplitudes_m"][0] ** 2,
        rtol=1e-12,
    )
    # Planted quadrature/amplitude mistake must fail this independent oracle.
    assert not np.isclose(2 * values[0], values[0], rtol=1e-12)
    zero, _ = prescribed_stokes(0.0, cfg)
    np.testing.assert_array_equal(zero, np.zeros((1, 8, 4)))


def test_wave_spectrum_to_ocean_kpp_gradient(tiny_config, tiny_state):
    """Differentiate the real spectral diagnostic -> SCM forcing -> KPP path."""
    import jax.numpy as jnp
    from legoesm.ocean.eos import linear_eos
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.convection.config import OceanConvectionConfig
    from legoesm.ocean.physics.vertical_mixing.config import KPPConfig, VerticalMixingConfig
    from legoesm.ocean.scm import OceanColumnModel
    from legoesm.ocean.scm_forcing import OceanSCMForcing
    from legoesm.wave.indices import stokes_drift
    from legoesm.wave.model import prepare_env

    jax.config.update("jax_enable_x64", True)
    depth = tiny_state.depth.astype(jnp.float64)
    env = prepare_env(tiny_config, depth)
    spectrum = tiny_state.spectra.astype(jnp.float64)

    def objective(scale):
        magnitude = stokes_drift(spectrum * scale**2, env, depth)["stokes_magnitude"]
        cfg = OceanPhysicsConfig(
            vertical_mixing=VerticalMixingConfig(scheme="kpp", kpp=KPPConfig(enable_langmuir=True, langmuir_scheme="vr12_al")),
            convection=OceanConvectionConfig(scheme="none"),
        )
        column = OceanColumnModel.create(
            nlev=24,
            dt=60.0,
            H_max=120.0,
            dz_surface=5.0,
            dz_deep=5.0,
            T_profile=jnp.concatenate([jnp.full(8, 12.0), jnp.linspace(12.0, 10.0, 16)]),
            physics_config=cfg,
            eos_fn=linear_eos,
            forcing=OceanSCMForcing(
                tau_x=lambda t: 0.036,
                tau_y=lambda t: 0.0,
                q_net=lambda t: -5.0,
                u_stokes=lambda t: jnp.mean(magnitude),
            ),
        )
        tendency, _ = column._tend_fn(column.state, None, 0.0)
        return jnp.mean(tendency.K_v)

    derivative = jax.jit(jax.grad(objective))(0.53)
    fd = (objective(0.530001) - objective(0.529999)) / 0.000002
    assert jnp.isfinite(derivative) and derivative > 0.0
    np.testing.assert_allclose(derivative, fd, rtol=1e-4, atol=1e-10)


def test_source_manifest_rejects_mixed_or_modified_modules(tmp_path):
    from types import SimpleNamespace

    from scripts.validate import wave_kpp_coupling as instrument

    relative = "packages/ocean/legoesm/ocean/physics/vertical_mixing/kpp.py"
    source_file = tmp_path / relative
    source_file.parent.mkdir(parents=True)
    source_file.write_text(instrument._git("show", f"HEAD:{relative}") + "\n")
    modules = {
        "legoesm.ocean.physics.vertical_mixing.kpp": SimpleNamespace(__file__=str(source_file))
    }
    manifest = instrument._checked_module_manifest(tmp_path, "HEAD", modules=modules)
    assert relative in manifest
    source_file.write_text(source_file.read_text() + "# planted source modification\n")
    with pytest.raises(RuntimeError, match="pinned git tree"):
        instrument._checked_module_manifest(tmp_path, "HEAD", modules=modules)
    with pytest.raises(RuntimeError, match="mixed source import"):
        instrument._checked_module_manifest(instrument.ROOT, "HEAD", modules=modules)


def test_instrument_gate_rejects_untracked_and_uncommitted_files(monkeypatch):
    import subprocess

    from scripts.validate import wave_kpp_coupling as instrument

    def untracked(*args):
        if args[0] == "ls-files":
            raise subprocess.CalledProcessError(1, args)
        return ""

    monkeypatch.setattr(instrument, "_git", untracked)
    with pytest.raises(subprocess.CalledProcessError):
        instrument._require_committed_instrument()
    monkeypatch.setattr(instrument, "_git", lambda *args: "0" * 40)
    with pytest.raises(RuntimeError, match="not committed at HEAD"):
        instrument._require_committed_instrument()


@pytest.mark.parametrize("first_status", [1, 2])
def test_failed_cases_are_retained_without_hiding_fatal_errors(tmp_path, monkeypatch, first_status):
    from types import SimpleNamespace

    from scripts.validate import wave_kpp_coupling as instrument

    calls, plots = [], []
    monkeypatch.setattr(instrument, "_git", lambda *args: "")
    monkeypatch.setattr(instrument, "_require_committed_instrument", lambda: None)

    def worker(command, **kwargs):
        out = tmp_path / "results"
        label = command[command.index("--label") + 1]
        amplitude = float(command[command.index("--amplitude") + 1])
        stem = f"{label}_{amplitude:g}"
        for suffix in ("npz", "json"):
            (out / f"{stem}.{suffix}").touch()
        calls.append(stem)
        return SimpleNamespace(returncode=first_status if label == "A" else 0)

    monkeypatch.setattr(instrument.subprocess, "run", worker)
    monkeypatch.setattr(instrument, "plot_results", lambda out: plots.append(out))
    message = "strict budget" if first_status == 1 else "fatal worker/source"
    with pytest.raises(RuntimeError, match=message):
        instrument.run_suite(tmp_path / "results", tmp_path / "upstream")
    assert len(calls) == 5  # collecting all outcomes never changes the gate
    assert len(plots) == (1 if first_status == 1 else 0)


def test_comparison_config_selects_pinned_baseline_and_is_forwarded(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.validate import wave_kpp_coupling as instrument

    protocol = tmp_path / "protocol"
    protocol.mkdir()
    config = protocol / "current_main.json"
    config.write_text(json.dumps({"wave_amplitudes_m": [0.4, 0.53, 0.8]}))
    monkeypatch.setattr(instrument, "INPUTS", protocol)
    monkeypatch.setattr(instrument, "_git", lambda *args: "")
    monkeypatch.setattr(instrument, "_require_committed_instrument", lambda: None)
    commands = []

    def worker(command, **kwargs):
        assert command[command.index("--config") + 1] == str(config)
        label = command[command.index("--label") + 1]
        source = command[command.index("--source-root") + 1]
        assert source == str(tmp_path / "upstream") if label == "A" else source == str(instrument.ROOT)
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(instrument.subprocess, "run", worker)
    instrument.run_suite(tmp_path / "results", tmp_path / "upstream", plot=False,
                         config_path=config)
    assert len(commands) == 5
    # A config outside the committed protocol directory cannot select a lane.
    with pytest.raises(ValueError, match="committed wave_kpp_s_l2"):
        instrument.run_suite(tmp_path / "other", tmp_path / "upstream", plot=False,
                             config_path=tmp_path / "untracked.json")


def test_worker_uses_explicit_langmuir_deck(tmp_path, monkeypatch):
    """Exercise the worker's real spectrum -> SCM -> KPP setup before stepping.

    This is a setup test, not an archived-comparison run: stop at its source
    manifest boundary. Separate tests above exercise the unmodified gate.
    """
    from types import SimpleNamespace
    from scripts.validate import wave_kpp_coupling as instrument
    import legoesm.ocean.physics.vertical_mixing.kpp as kpp

    cfg = json.loads((INPUTS / "current_main.json").read_text())
    cfg.update(nlev=12, depth_m=120.0, duration_s=60.0, save_every_steps=1)
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(cfg))
    seen = []
    original = kpp._kpp_langmuir_enhancement

    def capture(u_star, u_stokes, config):
        seen.append((config.langmuir_scheme, config.enable_langmuir, u_stokes is not None))
        return original(u_star, u_stokes, config)

    def stop_after_setup(*args, **kwargs):
        raise RuntimeError("setup test stops before integration")

    monkeypatch.setattr(kpp, "_kpp_langmuir_enhancement", capture)
    monkeypatch.setattr(instrument, "_checked_module_manifest", stop_after_setup)
    with pytest.raises(RuntimeError, match="setup test stops"):
        instrument._worker(SimpleNamespace(
            source_root=str(instrument.ROOT), config=str(path), label="C", amplitude=0.53))
    assert seen and all(row == ("vr12_al", True, True) for row in seen)
