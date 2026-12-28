"""Direct tests for scripts/validate/stablehlo_op_census.py (#2713).

The instrument is checked on programs whose census is known: a hand-written
StableHLO module (every counter and blocker class), then programs JAX itself
prints, so a change of JAX's text format cannot silently zero a counter.
"""
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "stablehlo_op_census", _ROOT / "scripts/validate/stablehlo_op_census.py")
m = importlib.util.module_from_spec(_SPEC)
sys.modules["stablehlo_op_census"] = m
_SPEC.loader.exec_module(m)

TEXT = """module @jit_f {
  func.func public @main(%arg0: tensor<4xf64>, %arg1: tensor<?x3xf32>) -> (tensor<4xf64>) {
    %cst = stablehlo.constant dense<1.0> : tensor<4xf64>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c64 = stablehlo.constant dense<1> : tensor<i64>
    %big = stablehlo.constant dense<0.0> : tensor<16x8xf32>
    %0 = stablehlo.add %arg0, %cst : tensor<4xf64>
    %1 = stablehlo.custom_call @lapack_dgetrf_ffi(%0) : (tensor<4xf64>) -> tensor<4xf64>
    %2 = stablehlo.custom_call @lapack_dpotrf_ffi(%1) : (tensor<4xf64>) -> tensor<4xf64>
    %3 = stablehlo.complex %0, %0 : tensor<4xcomplex<f64>>
    %4 = stablehlo.abs %arg1 : tensor<?x3xf32>
    %5:2 = stablehlo.while(%iterArg = %c, %iterArg_0 = %2) : tensor<i32>, tensor<4xf64>
     cond {
      %6 = stablehlo.compare  GT, %iterArg, %c,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %6 : tensor<i1>
    } do {
      %7 = stablehlo.cosine %iterArg_0 : tensor<4xf64>
      %8 = chlo.acos %7 : tensor<4xf64> -> tensor<4xf64>
      stablehlo.return %iterArg, %8 : tensor<i32>, tensor<4xf64>
    }
    %9 = call @helper(%5#1) : (tensor<4xf64>) -> tensor<4xf64>
    %10 = stablehlo.collective_permute %9, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64> : tensor<4xf64>
    %11 = stablehlo.custom_call @xla_ffi_python_cpu_callback(%c) {has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>]} : (tensor<i32>) -> tensor<i32>
    %12 = stablehlo.shift_left %c64, %c64 : tensor<i64>
    stablehlo.custom_call @xla_ffi_python_cpu_callback(%c) {has_side_effect = true} : (tensor<i32>) -> ()
    return %10 : tensor<4xf64>
  }
}
"""


def test_census_counts_a_known_module():
    c = m.census(TEXT)
    assert c["ops"]["stablehlo.constant"] == 4
    assert c["ops"]["stablehlo.return"] == 2 and c["ops"]["func.call"] == 1
    assert c["ops"]["chlo.acos"] == 1
    assert c["n_ops"] == 17                      # structural ops not counted
    assert "index" not in c["ops_by_type"]       # a layout attribute, not a value
    assert c["ops_by_type"]["64-bit integer bitwise"] == 1
    assert c["loops"] == {"while": 1, "case": 0, "if": 0}
    assert (c["while_trip_counts"], c["while_not_counted"]) == ([], 1)   # not `iv < N`
    assert c["custom_calls"] == {"lapack_dgetrf_ffi": 1, "lapack_dpotrf_ffi": 1,
                                 "xla_ffi_python_cpu_callback:returns": 1,
                                 "xla_ffi_python_cpu_callback": 1}
    assert c["ops_by_type"]["complex<f64>"] == 1
    assert c["ops_by_type"]["f32"] == 2 and c["ops_by_type"]["i1"] == 1
    assert c["dynamic_shape_ops"] == 2           # the signature and the abs
    assert c["signature_types"] == ["f32", "f64"]
    assert (c["largest_constant_bytes"], c["largest_constant"]) == (512, "tensor<16x8xf32>")


def test_blockers_per_target():
    c = m.census(TEXT)
    metal = m.blockers(c, "metalhlo")
    assert "op stablehlo.collective_permute x1" in metal
    assert "element type complex<f64> (1 ops)" in metal
    assert any(b.startswith("f64 computed as f32") for b in metal)
    assert "custom_call @lapack_dgetrf_ffi x1" in metal          # not routed
    assert not any("dpotrf" in b for b in metal)                 # routed (Cholesky)
    assert "custom_call @xla_ffi_python_cpu_callback:returns x1" in metal
    assert "custom_call @xla_ffi_python_cpu_callback x1" not in metal    # dropped
    assert "dynamic shapes (2 ops)" in metal
    assert "element type 64-bit integer bitwise (1 ops)" in metal
    assert not any("chlo" in b or "while" in b for b in metal)
    assert not any(b.startswith("f64") for b in m.blockers(c, "metalhlo", allow_demotion=True))
    ane = m.blockers(c, "ane")
    assert {"op stablehlo.cosine x1", "op chlo.acos x1", "while x1",
            "custom_call @lapack_dpotrf_ffi x1", "element type i32 (5 ops)"} <= set(ane)
    assert not any(b.startswith("op stablehlo.add") for b in ane)   # add runs there
    assert m.notes(c, "metalhlo") == ["1 loop(s) not unrollable: whole program on MPSGraph",
                                      "decomposed: chlo.acos"]


LOOPS = """module @loops {
  func.func public @main(%arg0: tensor<4xi1>, %arg1: tensor<4xcomplex<f32>>) -> (tensor<4xcomplex<f32>>) {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_1 = stablehlo.constant dense<1> : tensor<i32>
    %f = stablehlo.constant dense<false> : tensor<i1>
    %0 = stablehlo.reduce(%arg0 init: %f) applies stablehlo.or across dimensions = [0] : (tensor<4xi1>, tensor<i1>) -> tensor<i1>
    %1 = stablehlo.while(%iterArg = %c) : tensor<i32>
     cond {
      %c_2 = stablehlo.constant dense<12> : tensor<i32>
      %5 = stablehlo.compare  LT, %iterArg, %c_2,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %5 : tensor<i1>
    } do {
      %6 = stablehlo.add %iterArg, %c_1 : tensor<i32>
      stablehlo.return %6 : tensor<i32>
    }
    %2 = stablehlo.while(%iterArg = %c_1) : tensor<i32>
     cond {
      %c_3 = stablehlo.constant dense<12> : tensor<i32>
      %7 = stablehlo.compare  LT, %iterArg, %c_3,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %7 : tensor<i1>
    } do {
      stablehlo.return %iterArg : tensor<i32>
    }
    %9 = stablehlo.while(%iterArg = %c) : tensor<i32>
     cond {
      %c_4 = stablehlo.constant dense<12> : tensor<i32>
      %10 = stablehlo.compare  LT, %iterArg, %c_4,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %10 : tensor<i1>
    } do {
      %c_5 = stablehlo.constant dense<2> : tensor<i32>
      %13 = stablehlo.add %iterArg, %c_1 : tensor<i32>
      %11 = stablehlo.add %iterArg, %c_5 : tensor<i32>
      stablehlo.return %11 : tensor<i32>
    }
    %12 = stablehlo.reduce(%c64v init: %c64) applies stablehlo.or across dimensions = [0] : (tensor<3xi64>, tensor<i64>) -> tensor<i64>
    %14:2 = stablehlo.while(%iterArg = %c, %iterArg_0 = %c_1) : tensor<i32>, tensor<i32>
     cond {
      %c_6 = stablehlo.constant dense<12> : tensor<i32>
      %15 = stablehlo.compare  LT, %iterArg, %c_6,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %16 = stablehlo.compare  GT, %iterArg_0, %c,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %17 = stablehlo.and %15, %16 : tensor<i1>
      stablehlo.return %17 : tensor<i1>
    } do {
      %18 = stablehlo.add %iterArg, %c_1 : tensor<i32>
      %19 = stablehlo.subtract %iterArg_0, %c_1 : tensor<i32>
      stablehlo.return %18, %19 : tensor<i32>, tensor<i32>
    }
    %3 = "stablehlo.while"(%c) ({
    ^bb0(%a: tensor<i32>):
      stablehlo.return %f : tensor<i1>
    }, {
    ^bb0(%a: tensor<i32>):
      stablehlo.return %a : tensor<i32>
    }) : (tensor<i32>) -> tensor<i32>
    %4 = "stablehlo.case"(%c) ({
      stablehlo.return %c : tensor<i32>
    }) : (tensor<i32>) -> tensor<i32>
    %8 = "stablehlo.if"(%0) ({
      stablehlo.return %c : tensor<i32>
    }, {
      stablehlo.return %c_1 : tensor<i32>
    }) : (tensor<i1>) -> tensor<i32>
    return %arg1 : tensor<4xcomplex<f32>>
  }
}
"""


def test_loops_case_if_reducer_and_signature():
    c = m.census(LOOPS)
    assert c["loops"] == {"while": 5, "case": 1, "if": 1}
    # counted: i = 0, 1, ... while i < 12; not: start 1, step 2 (although the body
    # also computes i + 1), a condition `i < 12 and r > 0`, the generic form
    assert (c["while_trip_counts"], c["while_not_counted"]) == ([12], 4)
    assert c["reduce_bodies"]["stablehlo.or"] == 2 and "stablehlo.or" not in c["ops"]
    assert c["ops_by_type"]["64-bit integer bitwise"] == 1   # the i64 `or` reduce
    assert m.notes(c, "metalhlo") == ["4 loop(s) not unrollable: whole program on MPSGraph",
                                      "unrolls 12 loop trips"]
    metal = m.blockers(c, "metalhlo")
    assert {"element type complex<f32> (signature ops)",
            "element type 64-bit integer bitwise (1 ops)"} <= set(metal)
    ane = m.blockers(c, "ane")
    assert {"op stablehlo.or x2", "while x5", "case x1", "if x1"} <= set(ane)


def _lowered(f, *args):
    return m.census(jax.jit(f).lower(*args).as_text())


def test_census_of_text_jax_prints():
    x = jnp.ones(8, jnp.float32)
    c = _lowered(lambda x: jnp.sin(x) * 2.0, x)
    assert c["ops"]["stablehlo.sine"] == 1 and c["ops"]["stablehlo.multiply"] == 1
    assert m.blockers(c, "metalhlo") == []
    assert "op stablehlo.sine x1" in m.blockers(c, "ane")
    loop = _lowered(lambda x: jax.lax.fori_loop(0, 5, lambda i, y: y * 1.5, x), x)
    assert loop["loops"]["while"] == 1 and loop["while_trip_counts"] == [5]
    assert m.notes(loop, "metalhlo") == ["unrolls 5 loop trips"]
    fft = _lowered(lambda x: jnp.fft.fft(x).real, x)
    assert any("complex<f32>" in b for b in m.blockers(fft, "metalhlo"))


def test_cli_exit_status(tmp_path):
    ok = tmp_path / "ok.mlir"
    ok.write_text(jax.jit(lambda x: x + 1.0).lower(jnp.ones(3, jnp.float32)).as_text())
    assert m.main(["--mlir", str(ok)]) == 0
    bad = tmp_path / "bad.mlir"
    bad.write_text(TEXT)
    assert m.main(["--mlir", str(bad), "--target", "metalhlo"]) == 1


@pytest.mark.parametrize("grad", [False, True])
def test_a_registered_block_lowers(grad):
    c = m.census(m.lower_block("kessler", "fp32", grad))
    assert c["n_ops"] > 50 and m.blockers(c, "ane")   # the census ran on a real block
