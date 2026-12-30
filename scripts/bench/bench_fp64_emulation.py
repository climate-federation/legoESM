"""FP64 matrix products of the spectral transforms: native against emulated by 8-bit products.

arXiv:2609.37693 (issue 2762) builds FP64 matrix products from low-precision ones
(Ozaki scheme II).  NVIDIA's cuBLAS 13 holds an emulation of the same kind.  This script
calls that library through ctypes, without model code and without a new dependency, on
the operands the model itself multiplies.  It calls the classic gemm routines; JAX's own GPU
calls go through cuBLASLt, which is not timed here.  Each product is timed in two layouts:

  complex    one complex product: how einsum multiplies the wind step's matrix, and how
             it multiplied the real Legendre matrices (made complex) before PR 3260
  real       the same numbers, two real columns per complex one: for the Legendre
             matrices half the operations, and what the model does now (there as two
             calls of half the width); the wind step's matrix is truly complex, its
             real form saves nothing

and in four modes:

  native     the FP64 units
  automatic  emulated where cuBLAS expects a gain: the effect of its environment variable
  forced     emulated wherever cuBLAS can, number of digits chosen from the data
  forced55   the same with 55 bits (cuBLAS's fixed number, used in the paper)

A last row, int8, times the 8-bit products of a residue scheme alone, all in one call and
without any conversion.  A product that cuBLAS answers with "not supported" gets a row
without times (``refused`` holds the status).

With ``--cpu-only`` the script compares the accuracy of the paper's scheme with the native
product instead.  docs/performance/issue2762/paper_assessment.md holds the question and
the numbers that decide it.  Run on one GPU, with the CUDA 13 libraries on
LD_LIBRARY_PATH (JAX itself stays on the CPU, it only prepares the operands):

  JAX_PLATFORMS=cpu python scripts/bench/bench_fp64_emulation.py \
      --out results/fp64_emulation.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path
from unittest import mock

import numpy as np

INT8_PRODUCTS = 15  # coprime moduli <= 256 with product > K * 2^107, inner size K = 11 ... 2052
MATH_DEFAULT, MATH_FP64_EMULATED = 0, 8  # cublasMath_t
PERFORMANT, EAGER = 1, 2  # cublasEmulationStrategy_t
BITS_DYNAMIC, BITS_FIXED = 0, 1  # cudaEmulationMantissaControl
INT8, INT32 = 3, 10  # cudaDataType
COMPUTE_INT32 = 72  # cublasComputeType_t
WORKSPACE = 8 << 30  # bytes; the emulation never needs more (cuBLAS manual, 1.5.2.3)
NOT_SUPPORTED = 15  # CUBLAS_STATUS_NOT_SUPPORTED


class Refused(RuntimeError):
    """cuBLAS does not offer what was asked for."""


def model_products(truncation, n_levels, seed=0):
    """{name: (A, B, C)} of one synthesis, one analysis and one wind step.

    Recorded from the model's own calls: A (batch, M, K) is its matrix, B (batch, K, N) the
    field it multiplies, C (batch, M, N) the product it got.  The field has random phases and
    an energy spectrum of about n^-3.
    """
    import jax

    jax.config.update("jax_enable_x64", True)  # the spectral cores compute in FP64
    import jax.numpy as jnp
    from legoesm.grids import gaussian

    grid = gaussian.create_gaussian_grid(n_max=truncation)
    rng = np.random.default_rng(seed)
    shape = (grid.n_sh, 3 * n_levels)
    coeffs = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / (
        1.0 + np.asarray(grid.ls)[:, None]
    ) ** 2
    coeffs[np.asarray(grid.ms) == 0] = coeffs[np.asarray(grid.ms) == 0].real  # a real field

    out = {}

    def recorded(name, contract):
        def call(spec, a, b, *rest):
            c = contract(spec, a, b, *rest)
            operands, result = spec.split("->")
            left, right = operands.split(",")
            batch = [x for x in left if x in right and x in result]
            inner = [x for x in left if x in right and x not in result]
            rows = [x for x in left if x not in right]
            cols = [x for x in right if x not in left]

            def pack(x, axes, i, j):
                x = np.transpose(np.asarray(x), [axes.index(k) for k in batch + i + j])
                return x.reshape(-1, *x.shape[-2:])

            out[name] = (
                pack(a, left, rows, inner),
                pack(b, right, inner, cols),
                pack(c, result, rows, cols),
            )
            return c

        return call

    env = {"LEGOESM_SH_GEMM": "1", "LEGOESM_SH_GEMM_BF16": "0", "LEGOESM_SH_CHUNK_SIZE": "0"}
    legendre, einsum = gaussian._legendre_contract, jnp.einsum
    with mock.patch.dict(os.environ, env):
        with mock.patch.object(gaussian, "_legendre_contract", recorded("synthesis", legendre)):
            field = gaussian.sh_synthesis_3d(grid, jnp.asarray(coeffs))
        with mock.patch.object(gaussian, "_legendre_contract", recorded("analysis", legendre)):
            gaussian.sh_analysis_3d(grid, field)
        u, v = field[..., :n_levels], field[..., n_levels : 2 * n_levels]
        with mock.patch.object(jnp, "einsum", recorded("wind step", einsum)):
            gaussian.vordiv_from_uv_exact_3d(grid, u, v)
    return out


def as_real(a, b):
    """The same product in real numbers: a real matrix takes the field's real and
    imaginary parts as separate columns, a complex one becomes [[Re, -Im], [Im, Re]]."""
    if np.iscomplexobj(a):
        a = np.block([[a.real, -a.imag], [a.imag, a.real]])
        return a, np.concatenate([b.real, b.imag], axis=-2)
    if np.iscomplexobj(b):
        b = np.concatenate([b.real, b.imag], axis=-1)
    return a, b


def spread(size, count):
    """At most ``count`` indices, evenly spread over ``size``."""
    return np.unique(np.linspace(0, size - 1, count).astype(int))


def cut(x, axis, bits=53):
    """Each entry cut to ``bits`` bits below the largest of its row (or column): the only
    loss of the paper's scheme, whose integer product is exact and rounded once.  (Below,
    80-bit sums stand in for the exact ones; the test measures that this does not matter.)"""
    _, e = np.frexp(np.max(np.abs(x), axis=axis, keepdims=True))
    return np.ldexp(np.trunc(np.ldexp(x, bits - e)), e - bits)


def accuracy(name, a, b, columns=24):
    """Errors of the native product and of the paper's scheme against an 80-bit product,
    on some of the columns; per row of the result, over all batches and columns."""
    a, b = as_real(a, b)
    b = b[..., spread(b.shape[-1], columns)]
    wide = np.longdouble
    exact = np.matmul(a.astype(wide), b.astype(wide))
    size = np.sqrt(np.sum(exact**2, axis=-1))  # (batch, row)
    out = dict(case=name, columns=int(b.shape[-1]), size=size.astype(float).tolist())
    for scheme, c in (
        ("native", np.matmul(a, b)),
        ("scheme", np.matmul(cut(a, -1).astype(wide), cut(b, -2).astype(wide)).astype(float)),
    ):
        err2 = np.sum((c - exact) ** 2, axis=-1)
        out[scheme] = dict(
            relative_l2_error=float(np.sqrt(np.sum(err2) / np.sum(size**2))),
            error=np.sqrt(err2).astype(float).tolist(),
        )
    print(
        f"{name:18s} relative error: native {out['native']['relative_l2_error']:.2e}, "
        f"scheme {out['scheme']['relative_l2_error']:.2e}",
        flush=True,
    )
    return out


def complex_as_real(c, complex_matrix):
    """The complex product in the layout of the real one of :func:`as_real`."""
    return np.concatenate([c.real, c.imag], axis=-2 if complex_matrix else -1)


class Cublas:
    """The few calls needed of cuBLAS (13.0 update 2 or later) and the CUDA runtime."""

    def __init__(self):
        for name in [x for x in os.environ if x.startswith("CUBLAS_")]:
            del os.environ[name]  # each row sets its switches itself
        self.cuda = ctypes.CDLL("libcudart.so.13")
        self.blas = ctypes.CDLL("libcublas.so.13")
        self.handle = ctypes.c_void_p()
        self.ok(self.blas.cublasCreate_v2(ctypes.byref(self.handle)))
        # the manual recommends memory of its own for the emulation: no allocation while timed
        memory, size = self.alloc(WORKSPACE), ctypes.c_size_t(WORKSPACE)
        self.ok(self.blas.cublasSetWorkspace_v2(self.handle, memory, size))

    @staticmethod
    def ok(status):
        if status:
            kind = Refused if status == NOT_SUPPORTED else RuntimeError
            raise kind(f"CUDA or cuBLAS call failed with status {status}")

    def version(self):
        v = ctypes.c_int()
        self.ok(self.blas.cublasGetVersion_v2(self.handle, ctypes.byref(v)))
        return v.value

    def alloc(self, nbytes):
        p = ctypes.c_void_p()
        self.ok(self.cuda.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)))
        return p

    def free(self, *pointers):
        for p in pointers:
            self.ok(self.cuda.cudaFree(p))

    def put(self, x):
        x = np.ascontiguousarray(x)
        p = self.alloc(x.nbytes)
        self.ok(
            self.cuda.cudaMemcpy(p, ctypes.c_void_p(x.ctypes.data), ctypes.c_size_t(x.nbytes), 1)
        )
        return p

    def get(self, p, shape, dtype):
        x = np.empty(shape, dtype)
        self.ok(
            self.cuda.cudaMemcpy(ctypes.c_void_p(x.ctypes.data), p, ctypes.c_size_t(x.nbytes), 2)
        )
        return x

    def sync(self):
        self.ok(self.cuda.cudaDeviceSynchronize())

    def mode(self, name):
        """Set the emulation switches of the handle for one row."""
        math = MATH_DEFAULT if name == "native" else MATH_FP64_EMULATED
        strategy = PERFORMANT if name == "automatic" else EAGER
        bits = BITS_FIXED if name == "forced55" else BITS_DYNAMIC
        self.ok(self.blas.cublasSetMathMode(self.handle, math))
        self.ok(self.blas.cublasSetEmulationStrategy(self.handle, strategy))
        self.ok(self.blas.cublasSetFixedPointEmulationMantissaControl(self.handle, bits))

    def product(self, a, b, c, batch, m, k, n, dtype):
        """C = A B for row-ordered batches: cuBLAS stores by columns, so it gets C' = B' A'.

        8-bit products take ``b`` with its last two axes swapped, (batch, N, K)."""
        h, ll = self.handle, ctypes.c_longlong
        # per operand: pointer, (type,) row length, distance between batches
        if dtype == np.int8:
            # the tensor cores need B' transposed and n, k and all row lengths multiples of 4
            one, zero = ctypes.byref(ctypes.c_int(1)), ctypes.byref(ctypes.c_int(0))
            left, right = (b, INT8, k, ll(n * k)), (a, INT8, k, ll(m * k))
            out = c, INT32, n, ll(m * n)
            call = self.blas.cublasGemmStridedBatchedEx
            args = (h, 1, 0, n, m, k, one, *left, *right, zero, *out, batch, COMPUTE_INT32, -1)
        else:
            one, zero = (ctypes.c_double * 2)(1.0, 0.0), (ctypes.c_double * 2)(0.0, 0.0)
            routine = "cublasZgemm" if dtype == np.complex128 else "cublasDgemm"
            if batch == 1:  # as XLA does
                call = getattr(self.blas, routine + "_v2")
                args = h, 0, 0, n, m, k, one, b, n, a, k, zero, c, n
            else:
                left, right, out = (b, n, ll(k * n)), (a, k, ll(m * k)), (c, n, ll(m * n))
                call = getattr(self.blas, routine + "StridedBatched")
                args = h, 0, 0, n, m, k, one, *left, *right, zero, *out, batch
        self.ok(call(*args))


def time_product(lib, name, a, b, repeats):
    """Rows of one product: times per layout and mode, error against an 80-bit product."""
    calls, buffers, times, results = {}, [], {}, {}
    in_a_row = 10 if np.iscomplexobj(b) else 1  # the model's products are short: time several

    def prepare(layout, x, y, result_type, modes):
        batch, m, k = x.shape
        n = y.shape[1 if layout == "int8" else 2]
        out = lib.alloc(np.dtype(result_type).itemsize * batch * m * n)
        px, py = lib.put(x), lib.put(y)
        buffers.extend((px, py, out))
        for mode in modes:
            calls[layout, mode] = (
                (batch, m, k, n),
                lambda: lib.product(px, py, out, batch, m, k, n, x.dtype),
                lambda: lib.get(out, (batch, m, n), result_type),
            )

    modes = "native", "automatic", "forced", "forced55"
    ar, br = as_real(a, b)
    prepare("real", ar, br, np.float64, modes)
    if np.iscomplexobj(b):
        prepare("complex", a.astype(complex), b.astype(complex), np.complex128, modes)
    batch, m, k = ar.shape
    n4, k4 = (-(-x // 4) * 4 for x in (br.shape[2], k))
    rng = np.random.default_rng(1)
    residues = (
        rng.integers(-128, 128, (INT8_PRODUCTS * batch, i, k4), dtype=np.int8) for i in (m, n4)
    )
    prepare("int8", *residues, np.int32, ("native",))

    refused = {}
    for _ in range(repeats):  # the rows take turns; each timed call follows an untimed one
        for row, (_, call, result) in calls.items():
            if row in refused:
                continue
            try:
                lib.mode(row[1])
                call()
            except Refused:
                refused[row] = NOT_SUPPORTED
                continue
            lib.sync()
            start = time.perf_counter()
            for _ in range(in_a_row):
                call()
            lib.sync()
            times.setdefault(row, []).append(1e3 * (time.perf_counter() - start) / in_a_row)
            if row[0] != "int8" and row not in results:
                results[row] = result()
                if row[0] == "complex":
                    results[row] = complex_as_real(results[row], np.iscomplexobj(a))
    lib.free(*buffers)

    part = spread(batch, 8), spread(m, 128), spread(br.shape[2], 32)  # checked in 80 bits
    exact = np.matmul(
        ar[np.ix_(*part[:2])].astype(np.longdouble),
        br[part[0]][..., part[2]].astype(np.longdouble),
    )
    native, rows = results.get(("real", "native")), []  # None if cuBLAS refused it
    natives = [times[x, "native"] for x in ("real", "complex") if (x, "native") in times]
    best = min(map(np.median, natives), default=np.nan)
    for (layout, mode), (shape, *_) in calls.items():
        row = dict(case=name, layout=layout, mode=mode, shape=[int(x) for x in shape])
        if (layout, mode) in refused:
            rows.append(dict(row, refused=refused[layout, mode]))
            print(f"{name:18s} {layout:8s} {mode:10s} refused, status {NOT_SUPPORTED}", flush=True)
            continue
        ms = times[layout, mode]
        row.update(ms=ms, median_ms=float(np.median(ms)))
        if layout != "int8":
            got = results[layout, mode]
            row.update(
                relative_l2_error=float(
                    np.linalg.norm((got[np.ix_(*part)] - exact).astype(float))
                    / np.linalg.norm(exact.astype(float))
                ),
            )
            if native is not None:
                row["relative_l2_difference_to_native"] = float(
                    np.linalg.norm(got - native) / np.linalg.norm(native)
                )
            if (layout, "native") in results:
                # True: every number is the native one, so the FP64 units most likely did it
                row["same_as_native"] = bool(np.array_equal(got, results[layout, "native"]))
        rows.append(row)
        print(
            f"{name:18s} {layout:8s} {mode:10s} {row['median_ms']:10.4f} ms  "
            f"best native/this {best / row['median_ms']:7.3f}  "
            f"error {row.get('relative_l2_error', float('nan')):.1e}  "
            f"to native {row.get('relative_l2_difference_to_native', float('nan')):.1e}  "
            f"same as native {row.get('same_as_native')}",
            flush=True,
        )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--truncations", default="42,85,170,239")
    p.add_argument(
        "--levels", default="16,64,256", help="numbers of levels: the width of a product"
    )
    p.add_argument(
        "--squares", default="1024,2048,4096,8192", help="control: square products of this size"
    )
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument(
        "--cpu-only", action="store_true", help="accuracy of the paper's scheme only, no GPU"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    truncations, levels, squares = (
        [int(x) for x in text.split(",") if x]
        for text in (args.truncations, args.levels, args.squares)
    )
    lib = None if args.cpu_only else Cublas()
    payload = dict(
        cublas=lib and lib.version(),
        repeats=args.repeats,
        int8_products=INT8_PRODUCTS,
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        rows=[],
        accuracy=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def add(name, a, b):
        if lib:
            payload["rows"] += time_product(lib, name, a, b, args.repeats)
        else:
            payload["accuracy"].append(accuracy(name, a, b))
        args.out.write_text(json.dumps(payload))

    rng = np.random.default_rng(0)
    for n in squares if lib else ():
        add(f"square {n}", *rng.standard_normal((2, 1, n, n)))
    for t in truncations:
        for name, (a, b, _) in model_products(t, max(levels)).items():
            for n in levels if lib else (max(levels),):
                add(f"T{t} {name} L{n}", a, b[..., : b.shape[-1] * n // max(levels)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
