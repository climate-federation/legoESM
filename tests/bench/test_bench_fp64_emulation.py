"""The benchmark of issue 2762 multiplies what the model multiplies, in cuBLAS's argument order."""

# ruff: noqa: N802 - the stand-in library keeps the names of CUDA and cuBLAS
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))
import bench_fp64_emulation as bench  # noqa: E402


@pytest.fixture(scope="module")
def products():
    return bench.model_products(10, 2)


def test_operands_are_the_models_own(products):
    """A B is the product the transform itself got, and the real form holds the same numbers."""
    assert list(products) == ["synthesis", "analysis", "wind step"]
    assert not np.iscomplexobj(products["synthesis"][0]) and np.iscomplexobj(
        products["wind step"][0]
    )
    for name, (a, b, c) in products.items():
        assert a.ndim == b.ndim == c.ndim == 3 and np.any(c)
        tol = 1e-13 * np.max(np.abs(c))
        np.testing.assert_allclose(a @ b, c, rtol=0, atol=tol, err_msg=name)
        ar, br = bench.as_real(a, b)
        assert ar.dtype == br.dtype == np.float64
        np.testing.assert_allclose(
            ar @ br, bench.complex_as_real(c, np.iscomplexobj(a)), rtol=0, atol=tol
        )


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
        ctypes.memmove(dst, src, size)
        return 0

    def cudaDeviceSynchronize(self):
        return 0


class FakeBlas:
    """cuBLAS's documented meaning: C(m, n) = A(m, k) B(k, n), all stored by columns."""

    def __init__(self):
        self.math = self.strategy = self.bits = None
        self.log = []

    def cublasSetMathMode(self, h, mode):
        self.math = mode
        return 0

    def cublasSetEmulationStrategy(self, h, strategy):
        self.strategy = strategy
        return 0

    def cublasSetFixedPointEmulationMantissaControl(self, h, control):
        self.bits = control
        return 0

    def gemm(
        self,
        m,
        n,
        k,
        a,
        a_type,
        lda,
        sa,
        b,
        b_type,
        ldb,
        sb,
        c,
        c_type,
        ldc,
        sc,
        batch,
        a_transposed=False,
    ):
        def view(p, dtype, rows, cols, ld, stride):
            size = stride * (batch - 1) + ld * (cols - 1) + rows
            flat = np.frombuffer(
                (ctypes.c_char * (size * np.dtype(dtype).itemsize)).from_address(p.value), dtype
            )
            return [
                flat[i * stride :][np.arange(rows)[:, None] + ld * np.arange(cols)]
                for i in range(batch)
            ]

        self.log.append((self.math, self.strategy, self.bits, np.dtype(a_type).name))
        out = np.frombuffer(
            (ctypes.c_char * (batch * sc * np.dtype(c_type).itemsize)).from_address(c.value), c_type
        )
        left = view(a, a_type, *((k, m) if a_transposed else (m, k)), lda, sa)
        for i, (x, y) in enumerate(zip(left, view(b, b_type, k, n, ldb, sb), strict=True)):
            z = (x.T if a_transposed else x).astype(c_type) @ y.astype(c_type)
            out[i * sc :][np.arange(m)[:, None] + ldc * np.arange(n)] = z
        return 0

    def cublasDgemmStridedBatched(
        self, h, ta, tb, m, n, k, one, a, lda, sa, b, ldb, sb, zero, c, ldc, sc, batch
    ):
        return self.gemm(
            m,
            n,
            k,
            a,
            float,
            lda,
            sa.value,
            b,
            float,
            ldb,
            sb.value,
            c,
            float,
            ldc,
            sc.value,
            batch,
        )

    def cublasZgemmStridedBatched(
        self, h, ta, tb, m, n, k, one, a, lda, sa, b, ldb, sb, zero, c, ldc, sc, batch
    ):
        return self.gemm(
            m,
            n,
            k,
            a,
            complex,
            lda,
            sa.value,
            b,
            complex,
            ldb,
            sb.value,
            c,
            complex,
            ldc,
            sc.value,
            batch,
        )

    def cublasDgemm_v2(self, h, ta, tb, m, n, k, one, a, lda, b, ldb, zero, c, ldc):
        return self.gemm(m, n, k, a, float, lda, 0, b, float, ldb, 0, c, float, ldc, ldc * n, 1)

    def cublasGemmStridedBatchedEx(
        self,
        h,
        ta,
        tb,
        m,
        n,
        k,
        one,
        a,
        a_type,
        lda,
        sa,
        b,
        b_type,
        ldb,
        sb,
        zero,
        c,
        c_type,
        ldc,
        sc,
        batch,
        compute,
        algo,
    ):
        assert (a_type, b_type, c_type, compute) == (3, 3, 10, 72)
        # cuBLAS manual, "To use IMMA kernels": A transposed, B not, these sizes multiples of 4
        assert (ta, tb) == (1, 0) and not any(x % 4 for x in (m, k, lda, ldb, ldc))
        return self.gemm(
            m,
            n,
            k,
            a,
            np.int8,
            lda,
            sa.value,
            b,
            np.int8,
            ldb,
            sb.value,
            c,
            np.int32,
            ldc,
            sc.value,
            batch,
            a_transposed=True,
        )


def test_eight_bit_call_multiplies_its_operands():
    """The timed 8-bit call is A B' of its operands (its result is not used by the benchmark)."""
    lib = object.__new__(bench.Cublas)
    lib.cuda, lib.blas, lib.handle = FakeCuda(), FakeBlas(), None
    rng = np.random.default_rng(5)
    a, b = (
        rng.integers(-128, 128, (3, 5, 8), dtype=np.int8),
        rng.integers(-128, 128, (3, 12, 8), dtype=np.int8),
    )
    c = lib.alloc(4 * 3 * 5 * 12)
    lib.product(lib.put(a), lib.put(b), c, 3, 5, 8, 12, bench.INT8)
    want = a.astype(np.int32) @ np.swapaxes(b, -1, -2).astype(np.int32)
    assert np.array_equal(lib.get(c, want.shape, np.int32), want)


def test_every_row_is_the_right_product(products):
    """Through a stand-in library: a swapped size, stride or switch changes result or log."""
    lib = object.__new__(bench.Cublas)
    lib.cuda, lib.blas, lib.handle = FakeCuda(), FakeBlas(), None
    cases = dict(products, square=(*np.random.default_rng(0).standard_normal((2, 1, 12, 12)), None))
    for name, (a, b, _) in cases.items():
        lib.blas.log.clear()
        rows = {row["mode"]: row for row in bench.time_product(lib, name, a, b, repeats=2)}
        real_only = name == "square"
        assert set(rows) == {"native", "automatic", "forced", "forced55", "int8_only"} | (
            set() if real_only else {"model_call", "model_call_forced"}
        )
        for mode, row in rows.items():
            assert len(row["ms"]) == 2 and row["median_ms"] > 0
            if mode != "int8_only":
                assert (
                    row["relative_l2_error"] < 1e-14
                    and row["relative_l2_difference_to_native"] < 1e-14
                )
                assert row["same_bits_as_unforced"]
        assert rows["int8_only"]["products"] == 15
        kinds = set(lib.blas.log)
        assert {k[:3] for k in kinds if k[3] == "float64"} == {
            (0, 2, 0),
            (8, 1, 0),
            (8, 2, 0),
            (8, 2, 1),
        }
        assert {k[:3] for k in kinds if k[3] == "complex128"} == (
            set() if real_only else {(0, 2, 0), (8, 2, 0)}
        )
        assert {k[0] for k in kinds if k[3] == "int8"} == {0}
        assert not lib.cuda.buffers  # everything freed
        json.dumps(rows)


def test_scheme_is_exact_up_to_the_cut(tmp_path):
    """The cut keeps 53 bits below the largest entry; the residues give exactly the cut product."""
    from math import prod

    rng = np.random.default_rng(3)
    a = rng.standard_normal((1, 7, 40)) * 10.0 ** rng.integers(-12, 3, (1, 7, 40))
    b = rng.standard_normal((1, 40, 5)) * 10.0 ** rng.integers(-12, 3, (1, 40, 5))
    ca, cb = bench.cut(a, -1), bench.cut(b, -2)
    assert np.any(ca != a) and np.all(
        np.abs(ca - a) <= 2.0**-52 * np.max(np.abs(a), axis=-1, keepdims=True)
    )

    # the scheme itself, with the paper's INT8 form: residues, 8-bit products, Chinese remainders
    _, ea = np.frexp(np.max(np.abs(a), axis=-1, keepdims=True))
    _, eb = np.frexp(np.max(np.abs(b), axis=-2, keepdims=True))
    ia, ib = (np.trunc(np.ldexp(x, 53 - e)).astype(np.int64) for x, e in ((a, ea), (b, eb)))
    moduli = coprime_moduli(bench.INT8_PRODUCTS)
    window, total = prod(moduli), 0
    for m in moduli:
        ra, rb = (((x + m // 2) % m - m // 2).astype(np.int8) for x in (ia, ib))
        product = ra.astype(np.int32) @ rb.astype(np.int32)
        rest = window // m
        total = total + (product % m).astype(object) * (rest * pow(rest, -1, m))
    total = total % window
    total = np.where(total > window // 2, total - window, total)
    assert np.array_equal(total, ia.astype(object) @ ib.astype(object))
    scheme = np.vectorize(lambda x, e: float(np.ldexp(float(x), e)))(total, ea + eb - 106)
    wide = (ca.astype(np.longdouble) @ cb.astype(np.longdouble)).astype(float)
    np.testing.assert_allclose(scheme, wide, rtol=3e-16, atol=0)

    out = tmp_path / "x.json"
    assert (
        bench.main(["--truncations", "10", "--levels", "2", "--cpu-only", "--out", str(out)]) == 0
    )
    rows = json.loads(out.read_text())["accuracy"]
    assert [r["case"] for r in rows] == ["T10 synthesis", "T10 analysis", "T10 wind step"]
    assert all(0 < r[s]["relative_l2_error"] < 1e-14 for r in rows for s in ("native", "scheme"))


def coprime_moduli(count):
    from math import gcd

    moduli = []
    for m in range(256, 1, -1):
        if len(moduli) < count and all(gcd(m, x) == 1 for x in moduli):
            moduli.append(m)
    return moduli


def test_fifteen_moduli_are_enough_and_needed():
    """The count of 8-bit products: coprime numbers up to 256 whose product exceeds K 2^107."""
    from math import prod

    moduli = coprime_moduli(bench.INT8_PRODUCTS)
    assert prod(moduli) > 1762 * 2**107
    assert prod(moduli[:-1]) < 9 * 2**107
