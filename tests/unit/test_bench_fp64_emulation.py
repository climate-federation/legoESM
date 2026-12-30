"""The benchmark of issue 2762 multiplies what the model multiplies, in cuBLAS's argument order."""

# ruff: noqa: N802 - the stand-in library keeps the names of CUDA and cuBLAS
import ctypes
import json
import os
import sys
from fractions import Fraction
from math import gcd, prod
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))
import bench_fp64_emulation as bench  # noqa: E402

# mode: cublasMath_t, cublasEmulationStrategy_t, cudaEmulationMantissaControl
SWITCHES = {
    "native": (0, 2, 0),
    "automatic": (8, 1, 0),
    "forced": (8, 2, 0),
    "forced55": (8, 2, 1),
}


@pytest.fixture(scope="module")
def products():
    return bench.model_products(10, 2)


def test_operands_are_the_models_own(products):
    """A B is the product the transform itself got, and the real form holds the same numbers."""
    assert list(products) == ["synthesis", "analysis", "wind step"]
    assert [np.iscomplexobj(a) for a, _, _ in products.values()] == [False, False, True]
    for name, (a, b, c) in products.items():
        assert a.ndim == b.ndim == c.ndim == 3 and np.any(c)
        tol = 1e-13 * np.max(np.abs(c))
        np.testing.assert_allclose(a @ b, c, rtol=0, atol=tol, err_msg=name)
        ar, br = bench.as_real(a, b)
        assert ar.dtype == br.dtype == np.float64
        cr = bench.complex_as_real(c, np.iscomplexobj(a))
        np.testing.assert_allclose(ar @ br, cr, rtol=0, atol=tol, err_msg=name)


class FakeCuda:
    """Memory calls of the CUDA runtime on the host."""

    def __init__(self):
        self.buffers = {}

    def cudaMalloc(self, p, size):
        buf = ctypes.create_string_buffer(size.value)
        p._obj.value = ctypes.addressof(buf)
        self.buffers[p._obj.value] = buf
        return 0

    def cudaFree(self, p):
        del self.buffers[p.value]
        return 0

    def cudaMemcpy(self, dst, src, size, kind):
        device = {1: dst, 2: src}[kind]  # cudaMemcpyKind: to the device, from the device
        assert size.value == len(self.buffers[device.value])
        ctypes.memmove(dst, src, size)
        return 0

    def cudaDeviceSynchronize(self):
        return 0


class FakeBlas:
    """cuBLAS's documented meaning: C(m, n) = alpha op(A) op(B), all stored by columns.

    It knows only names that the library exports (the short ones are macros of its header)."""

    def __init__(self, buffers):
        self.buffers = buffers
        self.switches, self.log, self.mode = [None] * 3, set(), None
        self.refuses = {}  # mode: status, for products in batches

    def cublasCreate_v2(self, handle):
        return 0

    def cublasGetVersion_v2(self, h, version):
        version._obj.value = 130800
        return 0

    def cublasSetWorkspace_v2(self, h, memory, size):
        self.workspace = memory.value, size.value
        return 0

    def cublasSetMathMode(self, h, value):
        self.switches[0] = value
        return 0

    def cublasSetEmulationStrategy(self, h, value):
        self.switches[1] = value
        return 0

    def cublasSetFixedPointEmulationMantissaControl(self, h, value):
        self.switches[2] = value
        return 0

    def gemm(self, dtype, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, batch):
        def memory(p, dtype, ld, stride, rows, cols):
            index = np.arange(rows)[:, None] + ld * np.arange(cols)
            index = index + stride * np.arange(batch)[:, None, None]
            return np.frombuffer(self.buffers[p.value], dtype), index  # out of it: IndexError

        def operand(p, ld, stride, transposed, rows, cols):
            data, index = memory(
                p, dtype, ld, stride, *((cols, rows) if transposed else (rows, cols))
            )
            x = data[index].astype(out)
            return np.swapaxes(x, 1, 2) if transposed else x

        assert beta == 0
        self.log.add((self.mode, tuple(self.switches), np.dtype(dtype).name))
        out = np.int32 if dtype == np.int8 else dtype
        data, index = memory(c, out, ldc, sc, m, n)
        data[index] = alpha * (operand(a, lda, sa, ta, m, k) @ operand(b, ldb, sb, tb, k, n))
        return 0

    def cublasDgemmStridedBatched(self, *args, dtype=np.float64):
        h, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, batch = args
        x, y, z = (a, lda, sa.value), (b, ldb, sb.value), (c, ldc, sc.value)
        if self.mode in self.refuses:
            return self.refuses[self.mode]
        return self.gemm(dtype, ta, tb, m, n, k, alpha[0], *x, *y, beta[0], *z, batch)

    def cublasZgemmStridedBatched(self, *args):
        return self.cublasDgemmStridedBatched(*args, dtype=np.complex128)

    def cublasDgemm_v2(self, h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc):
        x, y, z = (a, lda, 0), (b, ldb, 0), (c, ldc, 0)
        return self.gemm(np.float64, ta, tb, m, n, k, alpha[0], *x, *y, beta[0], *z, 1)

    def cublasGemmStridedBatchedEx(self, h, ta, tb, m, n, k, alpha, *rest):
        a, a_type, lda, sa, b, b_type, ldb, sb, beta, c, c_type, ldc, sc, batch, *kind = rest
        assert (a_type, b_type, c_type, *kind) == (3, 3, 10, 72, -1)
        # cuBLAS manual, "To use IMMA kernels": A transposed, B not, these sizes multiples of 4
        assert (ta, tb) == (1, 0) and not any(x % 4 for x in (m, k, lda, ldb, ldc))
        x, y, z = (a, lda, sa.value), (b, ldb, sb.value), (c, ldc, sc.value)
        factors = alpha._obj.value, beta._obj.value
        return self.gemm(np.int8, ta, tb, m, n, k, factors[0], *x, *y, factors[1], *z, batch)


@pytest.fixture
def lib(monkeypatch):
    """The benchmark's own calls, on the stand-ins; the log also gets the name of the mode."""
    cuda, set_mode = FakeCuda(), bench.Cublas.mode
    blas = FakeBlas(cuda.buffers)

    def mode(self, name):
        blas.mode = name
        set_mode(self, name)

    libraries = {"libcudart.so.13": cuda, "libcublas.so.13": blas}
    monkeypatch.setattr(bench.ctypes, "CDLL", libraries.__getitem__)
    monkeypatch.setattr(bench, "WORKSPACE", 64)
    monkeypatch.setattr(bench.Cublas, "mode", mode)
    with mock.patch.dict(os.environ, {"CUBLAS_EMULATION_STRATEGY": "eager"}):
        lib = bench.Cublas()
        assert not [x for x in os.environ if x.startswith("CUBLAS_")]
        ((address, buffer),) = cuda.buffers.items()
        assert blas.workspace == (address, 64) and len(buffer) == 64
        yield lib


def test_eight_bit_call_multiplies_its_operands(lib):
    """The timed 8-bit call is A B' of its operands (the benchmark does not use its result)."""
    rng = np.random.default_rng(5)
    a, b = (rng.integers(-128, 128, (3, i, 8), dtype=np.int8) for i in (5, 12))
    c = lib.alloc(4 * 3 * 5 * 12)
    lib.mode("native")
    lib.product(lib.put(a), lib.put(b), c, 3, 5, 8, 12, a.dtype)
    want = a.astype(np.int32) @ np.swapaxes(b, 1, 2).astype(np.int32)
    assert np.array_equal(lib.get(c, want.shape, np.int32), want)


def test_every_row_is_the_right_product(products, lib):
    """A wrong size, stride, factor or switch changes the result or the log."""
    rng = np.random.default_rng(0)
    single = rng.standard_normal((1, 12, 8)), rng.standard_normal((1, 8, 20)), None
    for name, (a, b, _) in dict(products, single=single).items():
        lib.blas.log.clear()
        rows = bench.time_product(lib, name, a, b, repeats=2)
        layouts = {"real": "float64", "complex": "complex128"}
        if name == "single":
            del layouts["complex"]
        want = {(x, mode, SWITCHES[mode], layouts[x]) for x in layouts for mode in SWITCHES}
        assert lib.blas.log == {row[1:] for row in want} | {("native", SWITCHES["native"], "int8")}
        *fp64, int8 = rows
        assert {(row["layout"], row["mode"]) for row in fp64} == {row[:2] for row in want}
        for row in fp64:
            assert len(row["ms"]) == 2 and row["median_ms"] > 0 and row["same_as_native"]
            assert max(row["relative_l2_error"], row["relative_l2_difference_to_native"]) < 1e-14
        assert int8["layout"] == "int8" and int8["shape"][0] == 15 * a.shape[0]
        assert len(lib.cuda.buffers) == 1  # all freed but the workspace
        json.dumps(rows)


def test_a_refused_mode_is_a_row(lib):
    """Status 15 makes a row without times, the other rows go on; other failures stop."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 4, 5)), rng.standard_normal((2, 5, 3))
    lib.blas.refuses = {"forced": 15}
    rows = bench.time_product(lib, "batched", a, b, repeats=2)
    got = {row["mode"]: row for row in rows if row["layout"] == "real"}
    assert got["forced"]["refused"] == 15 and "median_ms" not in got["forced"]
    assert all(len(got[m]["ms"]) == 2 for m in ("native", "automatic", "forced55"))
    assert got["forced55"]["same_as_native"] and len(lib.cuda.buffers) == 1
    json.dumps(rows)
    lib.blas.refuses = {"native": 15}  # no reference left: rows still, without a difference
    rows = bench.time_product(lib, "batched", a, b, repeats=1)
    got = {row["mode"]: row for row in rows if row["layout"] == "real"}
    assert got["native"]["refused"] == 15 and got["forced"]["relative_l2_error"] < 1e-14
    assert "relative_l2_difference_to_native" not in got["forced"]
    lib.blas.refuses = {"forced": 14}
    with pytest.raises(RuntimeError, match="status 14"):
        bench.time_product(lib, "batched", a, b, repeats=1)


def largest_product(count, chosen=(), candidates=range(256, 1, -1), best=(0,)):
    """The ``count`` pairwise coprime numbers up to 256 with the largest product."""
    if len(chosen) == count:
        return max(best, chosen, key=prod)
    free = [m for m in candidates if all(gcd(m, x) == 1 for x in chosen)]
    for i, m in enumerate(free):
        if prod(chosen) * prod(free[i : i + count - len(chosen)]) <= prod(best):
            break
        best = largest_product(count, (*chosen, m), free[i + 1 :], best)
    return best


def test_fifteen_moduli_are_enough_and_needed():
    """The count of 8-bit products: coprime numbers up to 256 whose product exceeds K 2^107."""
    assert prod(largest_product(bench.INT8_PRODUCTS)) > 2052 * 2**107
    assert prod(largest_product(bench.INT8_PRODUCTS - 1)) < 11 * 2**107


@pytest.mark.skipif(np.finfo(np.longdouble).nmant < 63, reason="needs 80-bit numbers")
def test_accuracy_is_that_of_the_exact_scheme():
    """Rational arithmetic: residues give the cut product exactly; 80 bits measure its error."""
    rng = np.random.default_rng(3)
    a, b = (rng.standard_normal(s) * 10.0 ** rng.integers(-9, 3, s) for s in ((30, 40), (40, 25)))
    ca, cb = bench.cut(a, -1), bench.cut(b, -2)
    assert np.any(ca != a)
    assert np.all(np.abs(ca - a) <= 2.0**-52 * np.max(np.abs(a), axis=-1, keepdims=True))

    ea, eb = np.frexp(np.max(np.abs(a), 1))[1] - 53, np.frexp(np.max(np.abs(b), 0))[1] - 53
    ia, ib = np.ldexp(ca, -ea[:, None]).astype(np.int64), np.ldexp(cb, -eb).astype(np.int64)
    moduli = largest_product(bench.INT8_PRODUCTS)
    window, total = prod(moduli), 0
    for m in moduli:
        ra, rb = (((x + m // 2) % m - m // 2).astype(np.int8) for x in (ia, ib))
        product = ra.astype(np.int32) @ rb.astype(np.int32)
        rest = window // m
        total = total + (product % m).astype(object) * (rest * pow(rest, -1, m))
    total = (total + window // 2) % window - window // 2
    assert np.array_equal(total, ia.astype(object) @ ib.astype(object))

    to_fraction = np.frompyfunc(Fraction, 1, 1)
    scale = np.frompyfunc(lambda e: Fraction(2) ** int(e), 1, 1)(ea[:, None] + eb)
    exact = to_fraction(a) @ to_fraction(b)
    scheme = (total * scale).astype(float)  # one correct rounding
    size = float(np.sum(exact**2)) ** 0.5
    got = bench.accuracy("rational", a[None], b[None], columns=25)
    native = np.matmul(a[None], b[None][..., bench.spread(25, 25)])[0]  # the very same call
    for name, c in (("native", native), ("scheme", scheme)):
        error = float(np.sum((to_fraction(c) - exact) ** 2)) ** 0.5
        assert got[name]["relative_l2_error"] == pytest.approx(error / size, rel=0.01), name


def test_both_runs(tmp_path, lib):
    out = tmp_path / "x.json"
    args = ["--truncations", "10", "--levels", "1,2", "--squares", "8", "--out", str(out)]
    names = [f"T10 {name}" for name in ("synthesis", "analysis", "wind step")]

    assert bench.main([*args, "--cpu-only"]) == 0
    rows = json.loads(out.read_text())["accuracy"]
    assert [r["case"] for r in rows] == [f"{name} L2" for name in names]
    assert all(0 < r[s]["relative_l2_error"] < 1e-14 for r in rows for s in ("native", "scheme"))

    assert bench.main([*args, "--repeats", "1"]) == 0
    got = json.loads(out.read_text())
    columns = {r["case"]: r["shape"][3] for r in got["rows"] if r["layout"] == "complex"}
    assert columns == {
        f"{name} L{n}": n * w for name, w in zip(names, (3, 3, 1), strict=True) for n in (1, 2)
    }
    assert got["cublas"] == 130800 and got["rows"][0]["case"] == "square 8"
