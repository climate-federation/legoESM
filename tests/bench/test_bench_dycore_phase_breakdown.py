"""Direct tests for scripts/bench/bench_dycore_phase_breakdown.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "bench"
    / "bench_dycore_phase_breakdown.py"
)


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "bench_dycore_phase_breakdown", _SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dispatch_hardening_and_schedule_validation():
    mod = _load_mod()
    prev_x64 = bool(jax.config.jax_enable_x64)

    args = mod.build_arg_parser().parse_args(["--component", "ocean-latlon"])
    args.component = "nonexistent-grid"
    with pytest.raises(ValueError, match="Unknown component"):
        mod.run_benchmark(args)

    args = mod.build_arg_parser().parse_args(["--component", "ocean-latlon"])
    args.mode = "bad-mode"
    with pytest.raises(ValueError, match="Unknown mode"):
        mod.run_benchmark(args)

    args = mod.build_arg_parser().parse_args(["--component", "ocean-latlon"])
    args.precision = "float16"
    with pytest.raises(ValueError, match="Unknown precision"):
        mod.run_benchmark(args)

    args = mod.build_arg_parser().parse_args(["--component", "ocean-latlon", "--n-timing", "0"])
    with pytest.raises(ValueError, match="n_timing must be >= 1"):
        mod.run_benchmark(args)

    # Validation failures must not leak global x64 state.
    assert bool(jax.config.jax_enable_x64) == prev_x64


def test_count_hlo_materializations_exact_with_decoys():
    """Non-vacuity: exact counts on synthetic XLA HLO with metadata/comment decoys."""
    mod = _load_mod()
    hlo = "\n".join([
        "  // comment mentioning pad( and concatenate( and while(",
        "  %a = f32[6,4]{1,0} pad(%x, %c0), padding=1_1x0_0, metadata={op_name=\"concatenate(pad)\"}",
        "  %b = f32[6,8]{1,0} concatenate(%a, %a), dimensions={1}",
        "  %c = f32[6,8]{1,0} dynamic-update-slice(%b, %u, %i, %j)",
        "  %w = (s32[], f32[6,8]{1,0}) while(%init), condition=%cond, body=%body",
        "  ROOT %g = f32[4]{0} gather(%a, %idx), offset_dims={}",
        "  %s = f32[4]{0} select-and-scatter(%a, %b, %c0)",
    ])
    counts = mod.count_hlo_materializations(hlo)
    assert counts["pad"] == 1
    assert counts["concatenate"] == 1
    assert counts["dynamic-update-slice"] == 1
    assert counts["while"] == 1
    assert counts["gather"] == 1
    assert counts["fusion"] == 0
    assert counts["scatter"] == 0


def test_count_hlo_materializations_on_compiled_jax():
    """Verify real compiled XLA HLO reports while + dynamic-update-slice."""
    mod = _load_mod()

    def _fn(x, n_iters):
        def cond(carry):
            i, _acc = carry
            return i < n_iters

        def body(carry):
            i, acc = carry
            upd = jax.lax.dynamic_update_slice(acc, acc[:1, :2] + 1.0, (i % 2, 0))
            return i + 1, upd

        _, out = jax.lax.while_loop(cond, body, (jnp.int32(0), x))
        return out

    hlo = (
        jax.jit(_fn)
        .lower(jnp.ones((4, 4), dtype=jnp.float32), jnp.int32(5))
        .compile()
        .as_text()
    )
    counts = mod.count_hlo_materializations(hlo)
    assert counts["while"] >= 1
    assert counts["dynamic-update-slice"] >= 1


@pytest.mark.parametrize(
    "component,precision,extra_args,expected_phase",
    [
        ("ocean-latlon", "float32", ["--n-lat", "8", "--nlev", "4"], "baroclinic_tendencies_ms"),
        ("ocean-mpas", "float32", ["--subdivision", "1", "--nlev", "4"], "barotropic_solve_ms"),
        ("atm-latlon", "float32", ["--n-lat", "8", "--nlev", "4"], "dycore_step_fused_ms"),
        ("atm-mpas", "float32", ["--subdivision", "1", "--nlev", "4"], "dycore_step_fused_ms"),
        ("atm-fv3-duo", "float64", ["--resolution", "8", "--nlev", "5"], "dycore_step_fused_ms"),
    ],
)
def test_smoke_benchmark_all_components(
    tmp_path, component, precision, extra_args, expected_phase
):
    from legoesm.core.precision import get_policy

    mod = _load_mod()
    prev_x64 = bool(jax.config.jax_enable_x64)
    prev_policy = get_policy()

    json_out = tmp_path / f"{component}.json"
    md_out = tmp_path / f"{component}.md"
    hlo_dir = tmp_path / "hlo"
    argv = [
        "--component", component,
        "--precision", precision,
        "--mode", "fwd",
        "--block-steps", "2",
        "--n-blocks", "1",
        "--n-warmup", "1",
        "--n-timing", "2",
        "--dt", "60.0",
        "--dump-hlo-dir", str(hlo_dir),
        "--json-out", str(json_out),
        "--md-out", str(md_out),
        *extra_args,
    ]
    rc = mod.main(argv)
    assert rc == 0
    # Precision context must restore global x64 & policy after every run.
    assert bool(jax.config.jax_enable_x64) == prev_x64
    assert get_policy() == prev_policy

    data = json.loads(json_out.read_text())
    assert len(data) == 1
    rec = data[0]
    assert rec["component"] == component
    assert rec["state_finite"] is True
    assert rec["compile_s"] >= 0.0
    assert rec["fused_step_ms"] > 0.0
    assert rec["step_latency_ms"] > 0.0
    assert rec["sypd_fused"] > 0.0
    assert expected_phase in rec["phases_ms"]
    assert rec["phases_ms"][expected_phase] > 0.0
    assert rec["resolved_config"]
    assert rec["provenance"]["git_sha"]
    assert rec["hlo_ops"] is not None
    assert list(hlo_dir.glob("*.hlo.txt"))


def test_smoke_fwd_grad_mode_nonzero(tmp_path):
    mod = _load_mod()
    json_out = tmp_path / "grad.json"
    rc = mod.main([
        "--component", "ocean-latlon",
        "--precision", "float32",
        "--mode", "fwd-grad",
        "--n-lat", "8",
        "--nlev", "4",
        "--block-steps", "2",
        "--n-blocks", "1",
        "--n-warmup", "1",
        "--n-timing", "2",
        "--dt", "60.0",
        "--json-out", str(json_out),
    ])
    assert rc == 0
    rec = json.loads(json_out.read_text())[0]
    fg = rec["fwd_grad"]
    assert fg is not None
    assert fg["grad_finite"] is True
    assert fg["grad_nonzero"] is True
    assert fg["matched_fwd_loss_ms"] > 0.0
    assert fg["fwd_grad_ms"] > 0.0
