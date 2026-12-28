"""FP64 matrix products of the spectral transforms: native against emulated by 8-bit products.

arXiv:2609.37693 (issue 2762) builds FP64 matrix products from low-precision ones
(Ozaki scheme II).  NVIDIA's cuBLAS holds the same kind of emulation since CUDA 13.0
update 2.  This script calls that library through ctypes, without model code and
without a new dependency, on the operands the model itself multiplies, and times:

  model_call         the FP64 product in complex numbers, as einsum hands the real
                     Legendre matrix and the complex field to cuBLAS
  model_call_forced  the same call with the emulation forced: what the environment
                     variable alone would do
  native             the same numbers as a real product, two real columns per complex
                     one; the FP64 baseline
  automatic          that product, emulated where cuBLAS expects a gain
  forced             emulated wherever cuBLAS can, number of digits chosen from the data
  forced55           the same with 55 bits (cuBLAS's fixed number, used in the paper)
  int8_only          the 8-bit products a residue scheme needs, without any conversion

With ``--cpu-only`` it compares the accuracy of the paper's scheme with the native
product instead.  docs/performance/issue2762/paper_assessment.md holds the question and
the numbers that decide it.  Run on one GPU, with the CUDA 13 libraries on
LD_LIBRARY_PATH (JAX itself stays on the CPU, it only prepares the operands):

  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python scripts/bench/bench_fp64_emulation.py \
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

INT8_PRODUCTS = 15  # coprime moduli <= 256 with product > K * 2^107, inner size K = 9 ... 1762
MATH_DEFAULT, MATH_FP64_EMULATED = 0, 8  # cublasMath_t
PERFORMANT, EAGER = 1, 2  # cublasEmulationStrategy_t
BITS_DYNAMIC, BITS_FIXED = 0, 1  # cudaEmulationMantissaControl
REAL64, COMPLEX64X2, INT8, INT32 = 1, 5, 3, 10  # cudaDataType
COMPUTE_INT32 = 72  # cublasComputeType_t


def model_products(truncation, n_levels, seed=0):
    """{name: (A, B, C)} of one synthesis, one analysis and one wind step.

    Recorded from the model's own calls: A (batch, M, K) is its matrix, B (batch, K, N) the
    field it multiplies, C (batch, M, N) the product it got.  The field has random phases and
    an energy spectrum of about n^-3.
    """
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


def cut(x, axis, bits=53):
    """Each entry cut to ``bits`` bits below the largest of its row (or column): the only
    loss of the paper's scheme, whose integer product is exact and rounded once."""
    _, e = np.frexp(np.max(np.abs(x), axis=axis, keepdims=True))
    return np.ldexp(np.trunc(np.ldexp(x, bits - e)), e - bits)


def accuracy(name, a, b, columns=24):
    """Errors of the native product and of the paper's scheme against an 80-bit product,
    on some of the columns; per row of the result, over all batches and columns."""
    a, b = as_real(a, b)
    b = b[..., np.unique(np.linspace(0, b.shape[-1] - 1, columns).astype(int))]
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
        self.cuda = ctypes.CDLL("libcudart.so.13")
        self.blas = ctypes.CDLL("libcublas.so.13")
        self.handle = ctypes.c_void_p()
        self.ok(self.blas.cublasCreate_v2(ctypes.byref(self.handle)))

    @staticmethod
    def ok(status):
        if status:
            raise RuntimeError(f"CUDA or cuBLAS call failed with status {status}")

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
        emulate = "forced" in name or name == "automatic"
        self.ok(
            self.blas.cublasSetMathMode(
                self.handle, MATH_FP64_EMULATED if emulate else MATH_DEFAULT
            )
        )
        self.ok(
            self.blas.cublasSetEmulationStrategy(
                self.handle, PERFORMANT if name == "automatic" else EAGER
            )
        )
        self.ok(
            self.blas.cublasSetFixedPointEmulationMantissaControl(
                self.handle, BITS_FIXED if name == "forced55" else BITS_DYNAMIC
            )
        )

    def product(self, a, b, c, batch, m, k, n, kind):
        """C = A B for row-ordered batches: cuBLAS stores by columns, so it gets C' = B' A'.

        8-bit products take ``b`` with its last two axes swapped, (batch, N, K)."""
        ll = ctypes.c_longlong
        one, zero = (ctypes.c_double * 2)(1.0, 0.0), (ctypes.c_double * 2)(0.0, 0.0)
        if (
            kind == INT8
        ):  # on the tensor cores only with B' transposed and n, k, all row lengths multiples of 4
            one, zero = ctypes.byref(ctypes.c_int(1)), ctypes.byref(ctypes.c_int(0))
            self.ok(
                self.blas.cublasGemmStridedBatchedEx(
                    self.handle,
                    1,
                    0,
                    n,
                    m,
                    k,
                    one,
                    b,
                    INT8,
                    k,
                    ll(n * k),
                    a,
                    INT8,
                    k,
                    ll(m * k),
                    zero,
                    c,
                    INT32,
                    n,
                    ll(m * n),
                    batch,
                    COMPUTE_INT32,
                    -1,
                )
            )
            return
        d_or_z = "Z" if kind == COMPLEX64X2 else "D"
        if batch == 1:  # as XLA does
            self.ok(
                getattr(self.blas, f"cublas{d_or_z}gemm_v2")(
                    self.handle, 0, 0, n, m, k, one, b, n, a, k, zero, c, n
                )
            )
        else:
            self.ok(
                getattr(self.blas, f"cublas{d_or_z}gemmStridedBatched")(
                    self.handle,
                    0,
                    0,
                    n,
                    m,
                    k,
                    one,
                    b,
                    n,
                    ll(k * n),
                    a,
                    k,
                    ll(m * k),
                    zero,
                    c,
                    n,
                    ll(m * n),
                    batch,
                )
            )


REAL_MODES = ("native", "automatic", "forced", "forced55")


def time_product(lib, name, a, b, repeats, reference_batches=2):
    """Rows of one product: median time per mode, error against an 80-bit product."""
    batch, m, k = a.shape
    n = b.shape[-1]
    pick = np.unique(np.linspace(0, batch - 1, reference_batches).astype(int))
    rows, times, results = [], {}, {}
    of_model = np.iscomplexobj(b)
    base = dict(case=name, model_shape=[int(x) for x in (batch, m, k, n)] if of_model else None)
    ar, br = as_real(a, b)
    mr, kr, nr = ar.shape[1], ar.shape[2], br.shape[2]
    base["real_shape"] = [int(x) for x in (batch, mr, kr, nr)]
    sub = (
        slice(None, min(mr, 128)),
        slice(None, min(nr, 32)),
    )  # part of the product checked in 80 bits
    exact = np.matmul(
        ar[pick][:, sub[0]].astype(np.longdouble), br[pick][..., sub[1]].astype(np.longdouble)
    )

    calls, buffers = {}, []
    pa, pb = lib.put(ar), lib.put(br)
    pc = lib.alloc(8 * batch * mr * nr)
    buffers += [pa, pb, pc]
    for mode in REAL_MODES:
        calls[mode] = (
            lambda: lib.product(pa, pb, pc, batch, mr, kr, nr, REAL64),
            lambda: lib.get(pc, (batch, mr, nr), np.float64),
        )
    if of_model:
        za, zb = lib.put(a.astype(np.complex128)), lib.put(b.astype(np.complex128))
        zc = lib.alloc(16 * batch * m * n)
        buffers += [za, zb, zc]
        for mode in ("model_call", "model_call_forced"):
            calls[mode] = (
                lambda: lib.product(za, zb, zc, batch, m, k, n, COMPLEX64X2),
                lambda: complex_as_real(
                    lib.get(zc, (batch, m, n), np.complex128), np.iscomplexobj(a)
                ),
            )
    k4, n4 = -(-kr // 4) * 4, -(-nr // 4) * 4
    rng = np.random.default_rng(1)
    ia = lib.put(rng.integers(-128, 128, (batch, mr, k4), dtype=np.int8))
    ib = lib.put(rng.integers(-128, 128, (batch, n4, k4), dtype=np.int8))
    ic = lib.alloc(4 * batch * mr * n4)
    buffers += [ia, ib, ic]
    calls["int8_only"] = lambda: lib.product(ia, ib, ic, batch, mr, k4, n4, INT8), None

    for _ in range(repeats):  # the modes take turns; each timed call follows an untimed one
        for mode, (call, result) in calls.items():
            lib.mode(mode)
            call()
            lib.sync()
            start = time.perf_counter()
            call()
            lib.sync()
            times.setdefault(mode, []).append(1e3 * (time.perf_counter() - start))
            if result and mode not in results:
                results[mode] = result()
    lib.free(*buffers)

    native = results["native"]
    for mode, ms in times.items():
        factor = INT8_PRODUCTS if mode == "int8_only" else 1
        row = dict(
            base,
            mode=mode,
            products=factor,
            ms=[factor * t for t in ms],
            median_ms=factor * float(np.median(ms)),
        )
        if mode in results:
            got = results[mode]
            err = np.abs(got[pick][:, sub[0], sub[1]] - exact)
            row.update(
                relative_l2_error=float(np.sqrt(np.sum(err**2) / np.sum(exact**2))),
                # False: the emulation ran; True: cuBLAS took the native product
                same_bits_as_unforced=bool(
                    np.array_equal(
                        got, results["model_call" if mode.startswith("model_call") else "native"]
                    )
                ),
                relative_l2_difference_to_native=float(
                    np.linalg.norm(got - native) / np.linalg.norm(native)
                ),
            )
        rows.append(row)
        print(
            f"{name:18s} {mode:18s} {row['median_ms']:10.4f} ms  native/this "
            f"{np.median(times['native']) / row['median_ms']:7.3f}  "
            f"error {row.get('relative_l2_error', float('nan')):.1e}  to native "
            f"{row.get('relative_l2_difference_to_native', float('nan')):.1e}  "
            f"same bits as unforced {row.get('same_bits_as_unforced')}",
            flush=True,
        )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--truncations", default="42,85,170,239")
    p.add_argument("--levels", type=int, default=64)
    p.add_argument(
        "--squares", default="1024,2048,4096,8192", help="control: square products of this size"
    )
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument(
        "--cpu-only", action="store_true", help="accuracy of the paper's scheme only, no GPU"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    lib = None if args.cpu_only else Cublas()
    payload = dict(
        cublas=lib and lib.version(),
        levels=args.levels,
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
    for n in (int(x) for x in args.squares.split(",") if x and lib):
        add(f"square {n}", *rng.standard_normal((2, 1, n, n)))
    for t in (int(x) for x in args.truncations.split(",") if x):
        for name, (a, b, _) in model_products(t, args.levels).items():
            add(f"T{t} {name}", a, b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
