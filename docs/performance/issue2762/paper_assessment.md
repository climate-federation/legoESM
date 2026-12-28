# Issue 2762: double-precision matrix products from 8-bit ones — does it help here?

Paper: Mazumder, Calotoiu, Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All
You Have", arXiv:2609.37693v1 (29 Sep 2026), read in full. The first look at this issue
(`preregistration.md`, PR 2992) read the abstract and measured CPU steps only.

## 1. What the paper does

New GPUs multiply matrices of 4- to 8-bit numbers very fast and 64-bit ones slowly. The paper
gets a 64-bit product from many low-precision products ("Ozaki scheme II"):

1. scale each row of A and column of B by a power of two and cut the entries to 53-bit integers;
2. take the remainders of these integers modulo several small coprime numbers;
3. multiply the remainder matrices, one or more 8-bit (or FP8, FP6, FP4) products per modulus, exactly;
4. put the exact integer product together from the remainders and round once.

**New:** the choice of moduli and splittings is posed as an optimisation ("fewest low-precision
products") and solved exactly over a set of candidates, with lower bounds. This gives the first
FP6 schemes, an FP8 scheme with 30 products instead of 42, and an FP4 scheme with 59, which the
bounds show to be the fewest for a stated range of moduli. **Not new:** the scheme itself, and the
INT8 version (16 products, as before; its speed is within 0.96–1.09 of the older one).

**Evidence:** timings on three Blackwell GPUs, square products of size n = 8,192 to 32,768 with
random numbers, each result checked against the native one to 1e-12. Speed-up over native FP64,
smallest to largest n (Fig. 7):

| GPU (native FP64 rate) | INT8 | FP8 | FP4 | NVIDIA's own emulation, 55 bits |
|---|---|---|---|---|
| B200 (37 TF/s) | 3.3–4.1 | 1.8–1.9 | 1.6–2.2 | 0.7–4.0 |
| B300 (1.4 TF/s) | 8.4–8.8 | 54–66 | 54–83 | 40–77 |
| RTX PRO 6000 (1.9 TF/s) | 25–27 | 13–15 | 12–13 | 17–25 |

The 83x is on a GPU whose FP64 units were cut to 1.4 TF/s. The proofs are announced for a later version.
**Limits the authors state:** the four steps around the products cost n² against n³, so the count of
products decides only when all three dimensions are large (at n = 8,192 the products are 49–56 % of a call
on B200); a small entry next to a large one in its row loses digits, so the result can be *less* accurate
than native; FP8 sums are not exact on the previous generation (Hopper).

## 2. Where it would fit

**One file.** The large FP64 matrix products of the model are in `packages/core/legoesm/grids/gaussian.py`, for the
spectral cores: the Legendre transforms (`_legendre_contract`, called by every transform) and the step from winds to
vorticity and divergence (`vordiv_from_uv_exact_3d`, used when physics changes the winds). The other FP64 products are
small (levels × levels in the semi-implicit solves; one matrix times one vector per wave in the SFNO). The grid-point
cores, the ocean, the ice and the column physics have stencils and column solves, no large matrix products.

**What exists.** The transforms as batched products (default on GPUs), a bfloat16 variant, a microbenchmark
(`scripts/bench/bench_spectral_transform_micro.py`), and the CPU shares of PR 2992. A search for "ozaki", "residue
number" and "chinese remainder" finds nothing. **The method itself exists outside the repository:** NVIDIA's cuBLAS,
which JAX calls for these products, has held an emulation of FP64 "based on the Ozaki-I and Ozaki-II schemes" since
CUDA 13.0 update 2, for the A100 too. It is off by default; the environment variable `CUBLAS_EMULATE_DOUBLE_PRECISION=1`
switches it on without a change to our code. **What is missing:** our Python environment has CUDA 12.9, which lacks it.

**What our hardware allows.** Levante has A100 GPUs. They have no FP8, FP6 or FP4 units, so the new schemes cannot run.
INT8 can: 15 products are needed up to an inner size of 1,762. With NVIDIA's peak rates (INT8 624 TOP/s, FP64 19.5 TF/s) the gain
is at most 624 / (15 × 19.5) = **2.1x**, for infinitely large matrices and free conversions.

**Our matrices are small.** At T239 with 3 fields × 64 levels one transform is 480 products of 180 × 120 × 384.
The authors' own cost term (1/M + 1/N + 1/K) is 45 times larger there than at n = 8,192 (217 times at T42, 10 times at T1279).
The paper's library writes one 32-bit array per modulus and reads it back. At T239 that traffic, with the conversion of the
fields, needs at least 1.8–2.3 ms in the A100's memory (2.04 TB/s), against 0.41 ms for the native product at peak rate:
the emulation breaks even only if the native product runs below 16–21 % of its peak.
The wind step (240 complex products of 480 × 720 × 64 at T239) is no better: its third dimension is the number of levels.
And the product is a part of the transform: one T239 synthesis takes 5.6 ms on an A100 (PR 3196).

**Expectation: no gain on A100, several times slower at all our sizes. No gain in fidelity either:** both products
have errors near 1e-16 of the largest terms, and all other FP64 work of a step stays as it is.

## 3. The smallest decisive test

No model code. Take the matrices that the model's own transforms and wind step multiply (T42, T85, T170, T239; 3 fields ×
64 levels, winds 64 levels). Time on one A100, in one process: (a) the native product, (b) NVIDIA's emulation: automatic,
forced, and forced with 55 bits, (c) the 15 INT8 products alone, without any conversion. Check the results against an
80-bit reference. Square products of 1,024 to 8,192 are the control: there the emulation should gain on native with size.

- **Helps:** (b) at least 1.1 times faster than (a) at one of the model's sizes, errors no larger than native. Then
  measure a whole step (10 % is the bar in `acceptance_contract.md`).
- **Does not help:** the best of (b) more than three times slower than (a) at every size of the model (at n = 8,192 the
  paper's INT8 code is twice as fast as NVIDIA's emulation, at 32,768 equally fast), or (c) alone slower than (a).
- In between: undecided; the authors' own library would have to be timed.
