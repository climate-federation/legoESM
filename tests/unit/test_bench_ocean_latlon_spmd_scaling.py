"""Direct test for scripts/bench/bench_ocean_latlon_spmd_scaling.py.

Exercises the builder + the nd=1 single-device main() end-to-end on a tiny
grid (JSONL record shape) and the argument guards. The multi-device timing
path reuses make_sharded_ocean_step, whose correctness gate is
tests/parallel/test_latlon_ocean_spmd_step.py; the --multicontroller path is
cluster-gated (see the script docstring).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts" / "bench" / "bench_ocean_latlon_spmd_scaling.py")


def _load():
    spec = importlib.util.spec_from_file_location(
        "bench_ocean_latlon_spmd_scaling", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_model_and_state_tiny():
    mod = _load()
    model, state = mod.build_model_and_state(8, 16, 3)
    assert state.T.data.shape == (8, 16, 3)
    assert state.v.data.shape == (9, 16, 3)          # staggered v
    assert bool(np.isfinite(np.asarray(state.T.data)).all())
    # Perturbed, not the trivial rest state.
    assert float(np.max(np.abs(np.asarray(state.u.data)))) > 0.0


def test_main_single_device_writes_record(tmp_path, monkeypatch):
    mod = _load()
    out = tmp_path / "rec.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "bench", "--n-lat", "8", "--n-lon", "16", "--nlev", "3",
        "--n-devices", "1", "--steps", "2", "--warmup", "1",
        "--dt", "300.0", "--out", str(out)])
    assert mod.main() == 0
    rec = json.loads(out.read_text().strip().splitlines()[-1])
    assert rec["component"] == "ocean"
    assert rec["n_devices"] == 1 and rec["n_lat"] == 8
    assert rec["multicontroller"] is False
    # Measurement-contract fields (fused scan blocks + separate dispatch
    # probe): per-block times, the fused headline, and the individually-
    # synced latency — the retired per_step_ms key must NOT come back.
    assert len(rec["block_ms"]) == 2            # default --blocks 2
    assert rec["block_steps"] == 2              # --steps = per-block length
    assert rec["fused_step_ms"] > 0.0
    assert rec["step_latency_ms"] > 0.0
    assert rec["steady_median_ms"] > 0.0
    assert "per_step_ms" not in rec
    assert rec["precision"] == "float64"
    # One north + one south row of eta, using the policy's storage width.
    assert rec["halo_bytes_per_message"] == 2 * 16 * 8


@pytest.mark.parametrize("label,x64,mixed,width", [
    ("float32", False, "0", 4),
    ("float64", True, "0", 8),
    ("mixed", True, "1", 4),
])
@pytest.mark.parametrize("body_raises", [False, True])
def test_main_passes_policy_storage_to_body(
        monkeypatch, label, x64, mixed, width, body_raises):
    """The extracted body receives the live policy label/width, even in mixed mode."""
    from legoesm.core.numerics_mode import current_numerics
    from legoesm.core.precision import get_policy, set_policy

    mod = _load()
    old_policy, old_x64 = get_policy(), jax.config.jax_enable_x64
    old_numerics = current_numerics()
    monkeypatch.setenv("LEGOESM_OCEAN_MIXED", mixed)
    monkeypatch.delenv("LEGOESM_NEMO_EXACT", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "bench", "--n-lat", "8", "--n-lon", "16", "--nlev", "3",
        "--n-devices", "1", "--steps", "2"])
    calls = []

    def body(args, nd, n_lat, _prec_label, _dtype_bytes):
        calls.append((_prec_label, _dtype_bytes))
        assert (nd, n_lat, args.n_lon) == (1, 8, 16)
        assert current_numerics() == (old_numerics or "nemo_fast")
        assert np.dtype(get_policy().storage).itemsize == width
        if body_raises:
            raise RuntimeError("body failed")
        return 0

    monkeypatch.setattr(mod, "_main_body", body)
    try:
        jax.config.update("jax_enable_x64", x64)
        if body_raises:
            with pytest.raises(RuntimeError, match="body failed"):
                mod.main()
        else:
            assert mod.main() == 0
        assert calls == [(label, width)]
        assert current_numerics() == old_numerics
    finally:
        set_policy(old_policy)
        jax.config.update("jax_enable_x64", old_x64)


def test_main_rejects_bad_timing_window(monkeypatch):
    """--steps validated BEFORE any model/device work (a bad block length
    would otherwise surface only after the expensive build).  --warmup is
    CLI-compat-only and IGNORED: a warmup >= steps combination that the
    retired per-step slicing rejected must now be accepted (a one-step
    parity run with the default --warmup=2 was spuriously refused)."""
    mod = _load()
    monkeypatch.setattr(sys, "argv", [
        "bench", "--n-lat", "8", "--n-lon", "16", "--nlev", "3",
        "--n-devices", "1", "--steps", "0"])
    with pytest.raises(SystemExit, match="--steps"):
        mod.main()


def test_main_rejects_too_many_devices(monkeypatch):
    mod = _load()
    monkeypatch.setattr(sys, "argv", [
        "bench", "--n-lat", "8", "--n-lon", "16", "--nlev", "3",
        "--n-devices", "4096"])
    with pytest.raises(SystemExit, match="devices"):
        mod.main()


def test_main_rejects_indivisible_nlat(monkeypatch):
    if len(jax.devices()) < 2:
        pytest.skip("needs >=2 devices for an indivisible split")
    mod = _load()
    monkeypatch.setattr(sys, "argv", [
        "bench", "--n-lat", "9", "--n-lon", "16", "--nlev", "3",
        "--n-devices", "2"])
    with pytest.raises(SystemExit, match="not divisible"):
        mod.main()
