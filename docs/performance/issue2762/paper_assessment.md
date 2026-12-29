# Issue 2762: double-precision matrix products from 8-bit ones — does it help here?

Paper: Mazumder, Calotoiu, Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have",
arXiv:2609.37693v1 (29 Sep 2026), read in full (PR 2992 had read the abstract and measured CPU steps).

**Answer: do not write it ourselves, and leave NVIDIA's switch off.** The new part needs GPUs we do not have, our
matrices are small for it, and it does not make results more accurate. NVIDIA's library already holds the method; on our
A100 its classic product routines do not use it at the model's sizes unless forced, and forced they are 3 to 1,100 times
slower (section 3). JAX calls the library's other interface, cuBLASLt, which we did not time.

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
exact products. Outside: NVIDIA's cuBLAS emulates FP64 products on the A100 and newer, by Ozaki scheme I since CUDA 13.0
update 2 and also by scheme II since 13.4. Its classic routines have the switch `CUBLAS_EMULATE_DOUBLE_PRECISION=1`.
XLA hands our products to the library's other interface, cuBLASLt (measured: a step on the A100 makes 72
`__cublas$lt$matmul` calls and no `__cublas$gemm` call), where emulation is chosen by a compute type in each call; the
manual does not say whether the switch reaches it. Our environment has CUDA 12.9, which has no emulation, and the release
notes of 13.5 update 1 still list wrong results of it as a known issue.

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

**A factor of two without emulation, taken.** The Legendre matrices are real, but `jnp.einsum` made them complex to
multiply them with the complex field: half of the multiplications were by zero. PR 3260 keeps them real; the product
itself is 1.9 times faster (T239 synthesis, 64 levels, section 3), and one step of the
spectral core at T239 with 64 levels went from 91.6 to 79.6 ms on one A100.

## 3. The smallest decisive test

`scripts/bench/bench_fp64_emulation.py`, no model code. It takes the matrices that the model's own transforms and wind
step multiply (T42 to T239; 16, 64 and 256 levels, to cover the widths of a step with tracers) and times them on one A100
with the paper's cuBLAS (13.8.0.4, installed on Levante), as complex numbers (how the model multiplied before PR 3260,
and still does in the wind step) and as real ones. Each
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

### Result, 29 December 2026 (one A100, cuBLAS 13.8.0.4, median of 15)

36 model sizes (T42 to T239; synthesis, analysis, wind step; 16, 64, 256 levels). "Native" is the faster layout.

| product, levels | native (ms) | emulation forced, best (times slower) | 15 INT8 products alone (speed, native = 1) |
|---|---|---|---|
| T85 analysis, 64 | 0.075 | 63 | refused |
| T239 synthesis, 64 | 0.65 | 22 | refused |
| T239 analysis, 64 | 0.61 | 23 | 0.35 |
| T239 wind step, 64 | 2.4 | 12 | 0.57 |
| T239 wind step, 256 | 9.1 | 3.2 | 1.19 |

- **These are cuBLAS's classic routines (`cublasDgemm`, `cublasZgemm` and their batched forms), not the cuBLASLt calls
  that JAX makes.** The shapes and numbers are the model's; that cuBLASLt behaves the same is likely, not measured.
- **Where cuBLAS chooses, it does not emulate:** all 72 rows return the native numbers in the native time (within 6 %).
- **Forced, it emulates the batched products too, far more slowly:** 5 to 1,100 times slower, and 3.2 to 240 times with
  55 bits. All errors are at rounding level (at most 8e-16).
- **The control holds** for the forced rows: on squares of 1,024 to 8,192 the speed against native rises from 0.34 to
  0.90, and with 55 bits from 0.57 to 1.20.
- **The 15 INT8 products** were refused at 9 of the 36 sizes (status 15, "not supported", from cuBLAS's batched 8-bit
  call). At the other 27 they reach 0.10 to 1.19 of native speed, and 1.1 or more only in the wind step with 256 levels
  (T170 and T239).
- **What the rule says: in between**, because of those two sizes. The switch of the classic routines does not help. A version of our own would
  have to do all conversions in what the products leave: at T239, 256 levels, the products take 7.7 ms of the native
  9.1, so 0.6 ms are left to be 1.1 times faster. We do not expect that to be possible; it is not measured.

Two readings were fixed after seeing the numbers: rows that cuBLAS did not emulate are not counted as emulated rows, and
the control is read on the forced rows. In the synthesis the forced rows (53 bits) also return the native numbers, but
take 13 to 450 times as long as natively; we do not know what cuBLAS does inside.

## 4. When to look again

When the model is to run on a GPU with few FP64 units (B300, RTX PRO) or on Rubin, for which NVIDIA gives the FP64 matrix
rate only with emulation: start with NVIDIA's emulation and this script, and first find out how XLA's cuBLASLt calls can
ask for it. The FFTs of the transforms stay in FP64 even then.
