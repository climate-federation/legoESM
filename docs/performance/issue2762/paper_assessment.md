# Issue 2762: double-precision matrix products from 8-bit ones — does it help here?

Paper: Mazumder, Calotoiu, Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have",
arXiv:2609.37693v1 (29 Sep 2026), read in full. (`preregistration.md`, PR 2992, had read the abstract and measured CPU steps.)

**Answer: do not write it ourselves.** The new part needs GPUs we do not have, our matrices are small for it, it does not
make results more accurate, and NVIDIA's library already holds the method behind a switch. The factor of two that it
could give at best on our GPUs is available without it (end of section 2).

## 1. What the paper does

New GPUs multiply matrices of 4- to 8-bit numbers very fast and 64-bit ones slowly. The paper builds a 64-bit product
from many low-precision ones ("Ozaki scheme II"): scale each row of A and column of B and cut the entries to 53-bit
integers; take their remainders modulo several small coprime numbers; multiply the remainder matrices exactly in INT8,
FP8, FP6 or FP4; put the exact integer product together from the remainders and round once.

**New:** the moduli and splittings are chosen by an optimisation ("fewest low-precision products") with lower bounds. It
gives the first FP6 schemes, an FP8 scheme with 30 products instead of 42, and an FP4 scheme with 59 (another group
reached 59 at the same time), the fewest for a stated range of moduli. **Not new:** the scheme itself and its INT8 form
(16 products as before, 0.96 to 1.09 of the older version's time).

**Evidence:** timings on three Blackwell GPUs, random square matrices of size n = 8,192 to 32,768, checked against the
native result. Speed-up over native FP64, smallest to largest n (Fig. 7; the proofs are announced for a later version):

| GPU (native FP64 rate) | INT8 | FP8 | FP4 | NVIDIA's own emulation, 55 bits (INT8 run) |
|---|---|---|---|---|
| B200 (37 TF/s) | 3.3–4.1 | 1.8–1.9 | 1.6–2.2 | 1.7–4.0 |
| B300 (1.4 TF/s) | 8.4–8.8 | 54–66 | 54–83 | 45–77 |
| RTX PRO 6000 (1.9 TF/s) | 25–27 | 13–15 | 12–13 | 17–25 |

**Limits the authors state:** conversions cost n² against n³, so the count of products decides only when all three
dimensions are large (at n = 8,192 the products are 49–56 % of a call on B200); a result can be *less* accurate than
native when a row mixes large and small entries; FP8 sums are not exact on Hopper GPUs.

## 2. Where it would fit

**Places.** The large FP64 products of every step are in `packages/core/legoesm/grids/gaussian.py`: the Legendre
transforms (`_legendre_contract`) and winds to vorticity and divergence (`vordiv_from_uv_exact_3d`). Others have a small
dimension or run rarely: semi-implicit solves, SFNO mixing, the layer means of `physics/five.py`, `training/etki.py`.
The grid-point cores, the ocean and the ice use stencils and column solves.

**What exists.** Here: the transforms as batched products (default on GPUs), a microbenchmark, the CPU shares of PR
2992; nothing on residues or exact products. Outside: NVIDIA's cuBLAS, to which XLA hands these calls
(`cublasZgemmStridedBatched`), emulates FP64 "based on the Ozaki-I and Ozaki-II schemes", on the A100 since CUDA 13.0
update 2, switched on by `CUBLAS_EMULATE_DOUBLE_PRECISION=1`. Our environment has CUDA 12.9, which lacks it, and the
release notes of CUDA 13.5 update 1 still list wrong results of this emulation on the A100 and newer as a known issue.

**Hardware.** The A100 has no FP8, FP6 or FP4 units, so the new schemes cannot run on Levante. INT8 can. By the paper's
condition we need 15 products (inner sizes 9 to 1,762); by the data sheet (INT8 624 TOP/s, FP64 19.5 TF/s) the gain is
at most 624 / (15 × 19.5) = **2.1x**, if everything but the products were free.

**Our matrices are small.** At T239 with 3 fields × 64 levels a transform is 480 products of 180 × 120 × 384. The
authors' cost term (1/M + 1/N + 1/K) is 45 times larger there than at n = 8,192. If their cost law holds at such sizes,
the 8-bit products would be 2–3 % of a call and conversions the rest.

**Accuracy, measured** on the matrices of section 3 (CPU, 80-bit reference, T42 to T170): against native, the paper's
scheme has 0.3 to 0.5 of the error in the analysis and the wind step and 4 times the error in the synthesis, all between
1e-16 and 2e-15 of the result. No gain in fidelity.

**A cheaper factor of two.** The Legendre matrices are real, but `jnp.einsum` makes them complex before it multiplies
them with the complex field: half of the multiplications are by zero. Two real products give the same numbers to 2e-16
and were 1.5 to 2.8 times faster on a CPU node. A small change of its own (`perf/i2762-real-legendre-matrix`).

## 3. The smallest decisive test

`scripts/bench/bench_fp64_emulation.py`, no model code. It takes the matrices that the model's own transforms and wind step
multiply (T42 to T239, 64 levels) and times on one A100, in one process, with the paper's cuBLAS version (13.8.0.4,
installed on Levante): the call as the model makes it, with and without emulation; the same numbers as a native real
product; its emulation (automatic, forced, forced with 55 bits); the 15 INT8 products alone. Each row says whether the
emulation ran and its error. Square matrices of 1,024 to 8,192 are the control: if the emulation does not gain on native
with size there, the run is inconclusive.

- **Helps:** an emulated row at least 1.1 times faster than native at a size of the model, errors no larger. Then
  measure a whole step (10 % is the bar in `acceptance_contract.md`).
- **Does not help:** at every size of the model both the emulation and the 15 INT8 products alone are slower than
  native. Then neither the switch nor a version written in JAX (its 8-bit products are cuBLAS calls too) can win.
- **In between:** the switch does not help; our own version would have to do all conversions in the time left over.

This does not judge hand-written GPU kernels. The project has turned down an external GPU library for the transforms
before (`../scaling/spectral_gpu_feasibility.md`: gradients by hand, one more thing to build on every machine).

**Status, 28 December 2026:** script tested without a GPU (the test runs the complete INT8 scheme against exact integers
and the timing code against a stand-in for cuBLAS). The GPU job waits in the queue; its numbers belong here.

## 4. When to look again

When the model is to run on a GPU with few FP64 units (B300, RTX PRO, Rubin): start with NVIDIA's switch and this script.
The FFTs stay in FP64 even then, 28 % of the operations of a T170 transform, so free matrix products would make the
transform at most 3.6 times faster.
