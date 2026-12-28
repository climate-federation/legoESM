# Issue 2762: double-precision matrix products from 8-bit ones — does it help here?

Paper: Mazumder, Calotoiu, Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have",
arXiv:2609.37693v1 (29 Sep 2026), read in full (PR 2992 had read the abstract and measured CPU steps).

**Answer: do not write it ourselves.** The new part needs GPUs we do not have, our matrices are small for it, it does not
make results more accurate, and NVIDIA's library already holds the method behind a switch. The peak rates of our GPUs
point to a factor of two if all conversions were free; a similar factor is in reach without it (end of section 2, so far
measured on a CPU).

## 1. What the paper does

New GPUs multiply matrices of 4- to 8-bit numbers very fast and 64-bit ones slowly. The paper builds a 64-bit product
from many low-precision ones ("Ozaki scheme II"): cut each row of A and column of B to 53-bit integers with a common
scale; take remainders modulo several small coprime numbers; multiply the remainder matrices exactly in INT8, FP8, FP6
or FP4; put the exact integer product together from the remainders and round once.

**New:** the moduli and splittings are chosen by an optimisation ("fewest low-precision products") with lower bounds. It
gives the first FP6 schemes (not timed), an FP8 scheme with 30 products instead of 42, and an FP4 scheme with 59 (another
group reached 59 too), the fewest for a stated range of moduli. **Not new:** the scheme itself and its INT8 form (16
products as before; the older version takes 0.96 to 1.09 times as long).

**Evidence:** timings on three Blackwell GPUs, random square matrices of size n = 8,192 to 32,768, checked against the
native result. Speed-up over native FP64, smallest to largest n (Fig. 7; the proofs are announced for a later version):

| GPU (native FP64 rate) | INT8 | FP8 | FP4 | NVIDIA's own emulation, 55 bits (INT8 run) |
|---|---|---|---|---|
| B200 (37 TF/s) | 3.3–4.1 | 1.8–1.9 | 1.6–2.2 | 1.7–4.0 |
| B300 (1.4 TF/s) | 8.4–8.8 | 54–66 | 54–83 | 45–77 |
| RTX PRO 6000 (1.9 TF/s) | 25–27 | 13–15 | 12–13 | 17–25 |

**Limits the authors state:** conversions cost n² against n³ for the products, so all three dimensions must be large (at
n = 8,192 the products are 49–56 % of a call on B200); a result can be *less* accurate than native when a row mixes large
and small entries; on Hopper and Ada GPUs the FP8 sums are not exact, which would make the product wrong.

## 2. Where it would fit

**Places.** The large FP64 products of every step are in `packages/core/legoesm/grids/gaussian.py`: the Legendre
transforms (`_legendre_contract`) and winds to vorticity and divergence (`vordiv_from_uv_exact_3d`). Others have a small
dimension or run rarely: semi-implicit solves, SFNO mixing, the layer means of `physics/five.py`, `training/etki.py`.
The grid-point cores, the ocean and the ice use stencils and column solves.

**What exists.** Here: the transforms as batched products (default on GPUs) and a microbenchmark; nothing on residues or
exact products. Outside: NVIDIA's cuBLAS, to which XLA hands these calls (`cublasZgemmStridedBatched`), emulates FP64
products on the A100 and newer, by Ozaki scheme I since CUDA 13.0 update 2 and also by scheme II since 13.4.
`CUBLAS_EMULATE_DOUBLE_PRECISION=1` switches it on. Our environment has CUDA 12.9, which lacks it, and the release notes
of 13.5 update 1 still list wrong results of this emulation as a known issue.

**Hardware.** The A100 has no FP8, FP6 or FP4 units, so the new schemes cannot run on Levante. INT8 can. By the paper's
exactness condition we need 15 products (our calculation, inner sizes 11 to 2,052). With both units at their peak rate
(INT8 624 TOP/s, FP64 19.5 TF/s) and free conversions the gain is 624 / (15 × 19.5) = **2.1x**. Real rates can differ,
so the test below times these 15 products alone.

**Our matrices are small.** At T239 with 3 fields × 64 levels a transform is 480 products of 180 × 120 × 384. The
authors' cost term for the conversions (1/M + 1/N + 1/K) is 45 times larger there than at n = 8,192, where conversions
already take half of a call on B200. This points to a loss here; for the A100 it is no proof.

**Accuracy, measured** on the matrices of section 3 (CPU, 80-bit reference, T42 to T170): against native, the paper's
scheme has 0.3 to 0.5 of the error in the analysis and the wind step and 4 times the error in the synthesis, all below
2e-15 of the result. No gain in fidelity.

**The same factor without emulation.** The Legendre matrices are real, but `jnp.einsum` makes them complex to multiply
them with the complex field: half of the multiplications are by zero. Two real products give the same numbers to 2e-16
and were 1.5 to 2.8 times faster on a CPU node. That is a small change of its own, not part of this one.

## 3. The smallest decisive test

`scripts/bench/bench_fp64_emulation.py`, no model code. It takes the matrices that the model's own transforms and wind
step multiply (T42 to T239; 16, 64 and 256 levels, to cover the widths of a step with tracers) and times them on one A100
with the paper's cuBLAS (13.8.0.4, installed on Levante), as complex numbers like the model today and as real ones. Each
layout runs natively and emulated: where cuBLAS expects a gain (the effect of the switch alone), forced, and forced with
55 bits. A last row times the 15 INT8 products alone. Errors are taken against 80-bit products. Square matrices of 1,024
to 8,192 are the control: if the emulation does not gain on native with size there, the run is inconclusive. "Native" is
the faster of the two layouts.

- **Helps:** an emulated row at least 1.1 times faster than native at one of the model's sizes, with errors at rounding
  level (below 1e-14). Then measure a whole step (10 % is the bar in `acceptance_contract.md`).
- **Fast but wrong:** an emulated row that beats native but misses the error limit proves nothing about speed; NVIDIA's
  known defect (section 2) is the likely cause. Leave the row out and call the run inconclusive for the switch.
- **Does not help:** at all of the model's sizes every emulated row and the 15 INT8 products alone take at least 1.1
  times as long as native. Then the switch is out, and so is a version of our own on cuBLAS's 8-bit products, to which
  the conversions would come on top.
- **In between:** the switch does not help; our own version would have to do all conversions in the time left over.

This does not judge hand-written GPU kernels. The project has turned down a library of that kind for the transforms
before: gradients by hand, one more thing to build on every machine (`../scaling/spectral_gpu_feasibility.md`).

**Status, 28 December 2026:** script tested without a GPU (exact integer and rational arithmetic for the scheme, a
stand-in for cuBLAS for the calls). The GPU job waits in the queue; its numbers belong here.

## 4. When to look again

When the model is to run on a GPU with few FP64 units (B300, RTX PRO) or on Rubin, for which NVIDIA gives the FP64 matrix
rate only with emulation: start with NVIDIA's switch and this script. The FFTs of the transforms stay in FP64 even then.
