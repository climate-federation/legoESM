# Running legoESM on neural processors (issue 2713)

**Question.** What would it take to run the model on neural processing units:
Apple's GPU and Neural Engine through
[MetalHLO](https://github.com/pedronahum/MetalHLO), and other NPUs that take
StableHLO or ONNX? Which part could run there first?

**Answer.** Every block we lowered uses only operations that MetalHLO's
Apple-GPU path lists, and every loop is a short counted loop it can unroll.
In a float32 build eight of twelve blocks have no blocker at all; the whole
MPAS step with the CAM6 suite (lowered in float64 only) has none besides its
precision. Three things stand in the way: production runs float64, which
MetalHLO silently computes as float32; the spectral dycore and the SFNO
emulator use complex numbers, which MetalHLO cannot parse; and runtime
checks (`eqx.error_if`) become host round trips it refuses. The Neural
Engine takes float16 only and no loops, gathers or scatters, so no dynamics
or physics block can go there. The SFNO emulator is the first candidate,
once its spherical-harmonic transform and spectral convolution are written
in real float32 arithmetic.

## The target, as read from its source

MetalHLO at commit `4461f6a` (2026-12-23; no tagged release, Python plugin
`jax-metalhlo` 0.1.0, Apache-2.0; its author tests it with JAX 0.12.2, this
model's environment has JAX 0.10.0):

| Question | What MetalHLO does |
|---|---|
| Input | StableHLO. As a JAX PJRT plugin it receives MLIR bytecode (a portable VHLO artifact), turns it back into text with JAX's own MLIR bindings in a Python subprocess, applies about 30 regular-expression rewrites, and parses the text with its own Swift parser. VHLO carries StableHLO only, so CHLO operations arrive decomposed. |
| Operations | About 110 kinds: elementwise, `dot_general`, `reduce`, `reduce_window`, `gather`, `scatter` (add/max/min/mul/set), `sort`, `fft`, `while`, `if`, `case`, RNG. Cholesky and triangular solve on the GPU; SVD, QR, eigh on the CPU. |
| Custom calls | Six LAPACK targets, plus its own fused kernels. Any other target is a compile error. Debug prints are dropped; callbacks that return values (`pure_callback`, `eqx.error_if`) are refused. |
| Precision | float32, float16, bfloat16. **float64 is computed as float32** (Metal has no double); buffers are converted at the boundary, silently. **No complex type**: a `complex<f32>` tensor does not parse. No 64-bit integer bitwise operations. |
| Shapes | Static only. |
| Loops | Through the plugin, a counted loop (`i` from 0 while `i < N`, N ≤ 1000) is unrolled into straight-line code. Any other `while` sends the whole program to Apple's MPSGraph, which "can crash on complex multi-op loop bodies" (its README). `case` computes every branch and selects. |
| Devices | One GPU. Several devices are simulated in one process with `all_reduce` only: no `collective_permute`, so no halo exchange. |
| Neural Engine | Only through a CoreML path: 27 operation kinds, **every value float16**, no loops, gathers, scatters, sorts, `case` or custom calls. Its automatic mode sends only matrix products with 10 million outputs or more there. |
| Tests | 1,324 of its own; 191 of the 277 StableHLO conformance tests pass, 86 are skipped (complex, small and 64-bit integers, integer matrix products). |

Other NPUs take ONNX, not StableHLO. Intel's NPU computes in float16 or int8
and accepts static shapes only
([OpenVINO](https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html));
Qualcomm's HTP runs float16 or quantized graphs
([ONNX Runtime QNN](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)).
From JAX, ONNX is reached only through third-party converters. They share
the Neural Engine's precision limit.

## What the model needs

One step of each block, lowered for the CPU at the smallest size the code
accepts (no compile, no run), counted by `scripts/validate/stablehlo_op_census.py`
(JAX 0.10.0, 2026-12-28). Operations are for the float32 build (x64 off;
the spectral and SFNO grids cannot be built without x64, so theirs is the
float32 policy under x64). "float64 ops" is the share of operations on
float64 in the production float64 build and, second, under the float32
policy with x64 on, as the project's float32 deck runs.

| Block | Ops (gradient) | float64 ops, production / float32 policy | complex | loops, all counted: trips | case | gather + scatter | largest constant | MetalHLO GPU blockers, float32 build |
|---|---|---|---|---|---|---|---|---|
| Shallow water, lat-lon 24x48 | 1,880 (3,412) | 93 % / 18 % | 0 % | none | 0 | 36 | 9 kB | none |
| Hydrostatic FV3 cube, C12 L5 | 27,054 (77,642) | 71 % / 1 % | 0 % | 36: 180 | 1 | 1,166 | 140 kB | none |
| Hydrostatic MPAS, 162 cells L8 | 853 (2,396) | 53 % / 4 % | 0 % | 1: 5 | 0 | 29 | 38 kB | none |
| Hydrostatic spectral, T10 L8 | 2,688 (6,138) | 46 % / 38 % | 44 % | none | 0 | 72 | 8 kB | float64 run as float32, complex numbers |
| Radiation, RRTMGP with clouds | 31,762 (52,909) | 62 % / 62 % | 0 % | 2: 15 | 1 | 1,375 | 7,741 kB | none |
| Deep convection, ZM | 10,916 (20,954) | 84 % / 41 % | 0 % | 18: 490 | 0 | 5 | 2 kB | none |
| Boundary layer, CLUBB | 14,765 (31,955) | 80 % / 4 % | 0 % | 33: 1,120 | 7 | 211 | 1 kB | none |
| Microphysics, Morrison (MG2) | 2,836 (5,704) | 95 % / 18 % | 0 % | 6: 120 | 3 | 0 | 1 kB | none |
| Microphysics, Kessler | 449 (2,315) | 94 % / 8 % | 0 % | 1: 256 | 1 | 2 | 1 kB | host callback |
| Ocean, lat-lon 16x32 L5 | 5,615 (17,199) | 89 % / 28 % | 0 % | 10: 54 | 15 | 50 | 4 kB | none |
| SFNO emulator, 2 blocks | 350 (941) | 57 % / 55 % | 24 % | none | 0 | 10 | 69 kB | float64 run as float32, complex numbers |
| Whole MPAS step, simple physics | 8,498 (28,345) | 77 % / 5 % | 0 % | 19: 384 | 1 | 122 | 38 kB | host callback |
| Whole MPAS step, CAM6 suite | 101,631 (335,549) | 62 % / - | 0 % | 140: 1,242 | 25 | 2,069 | 3,871 kB | none (float64 build) |

![Share of StableHLO operations by kind per block, with MetalHLO blockers, and the float64 share of the production build](npu_portability_2713.png)

Apart from the host callbacks, no block contains a custom call (LAPACK or
other), a sort or a dynamic shape. Every loop is a counted loop of at most
256 trips, so MetalHLO would unroll all of them (the CAM6 whole step into
1,242 copies of loop bodies). Gathers and
scatters (unstructured meshes, table look-ups, in-place updates) and `case`
are supported on the GPU and refused by the Neural Engine. With
`EQX_ON_ERROR=nan` the host callbacks of Kessler and the whole MPAS step
disappear (measured: 2 to 0), with no change to model code.

## Precision

* Production is float64 (`config/amip/amip_production.yaml`); in that build
  46 to 95 % of all operations are on float64, all of them on MetalHLO
  silently in float32: a hidden precision change, so the tool counts it as a
  blocker.
* The float32 policy is not a float32 program: with x64 on, 1 to 62 % of the
  operations stay float64 (column above). Only an x64-off build is float32
  throughout, and then the spectral grids cannot be built.
* Radiation already runs in float32 on MPAS (driver default
  `mpas_rrtmgp_fp32: True`; the standalone configuration lowered here does
  not, hence its 62 %).
* The project's float32 results: the single-precision deck keeps land and
  microphysics in float64, because in plain float32 the two-leaf canopy solve
  fails to converge in 43 % of land columns on the first step and the run
  blows up within a day, and by owner ruling for microphysics
  (`amip_production_fp32_land64_micro64.yaml`); production stays float64
  until a paired one-year float32-versus-float64 gate passes. On the A100,
  float32 division is not correctly rounded, and the same float32 cube step
  conserved tracer mass about 50 times worse than on the CPU (project
  measurement, 2026-12-09): conservation must be re-measured on any new
  backend.
* No run configuration keeps the model state in float16 (tests use float16
  only for operators, solvers and mesh caches), and none could: its largest
  value is 65,504, so surface pressure in pascals overflows, and it resolves
  300 K only to 0.25 K. Only network weights and matrix products (with
  float32 sums) are candidates.

## What removes each blocker, by effort

1. **float64.** Build with x64 off and the float32 policy: no code, but only
   where float32 is acceptable, which excludes land and microphysics (above).
   Each block then needs a float32-versus-float64 conservation check on the
   Mac.
2. **Host callbacks from runtime checks** (Kessler, whole MPAS step).
   `EQX_ON_ERROR=nan`, Equinox's own switch: a failed check yields NaN
   instead of a host round trip. No code.
3. **Complex numbers** (SFNO, spectral dycore). Write the spherical-harmonic
   transform in real arithmetic: the Fourier and Legendre steps as real
   matrix products. For the SFNO that is the transform plus its spectral
   convolution, whose weights are complex float64 today and which refuses
   x64 off (`ml/spectral_conv.py`): real and imaginary float32 parts instead,
   and an equivalence test against today's network. The FFTs, gathers,
   scatters and pads in its lowered program sit in the transform, so the same
   change also clears most of what the Neural Engine refuses. For the
   spectral dycore it is every spectral lane plus a grid that builds without
   x64: the largest effort.
4. **Several devices.** MetalHLO has no `collective_permute`; the halo
   exchange cannot run. Single device only; nothing to change on our side.
5. **Neural Engine for dynamics or physics.** float16 state, no loops or
   gathers: not a target.

## Recommendation and decisions

Worth one small step, not a port. Start with the SFNO emulator: it is a
neural network, it tolerates float32, and its step has no loops and few
operations. It needs its transform and spectral convolution in real
float32 arithmetic (today its grid and weights need x64, and 55 % of its
operations stay float64 under the float32 policy); then it would have no
blocker on the Apple GPU. A zero-code
smoke test can come first: the float32 lat-lon shallow-water step through
MetalHLO's GPU path, compared with the CPU. The production model is not a
candidate: land and microphysics need float64, the spectral dycore needs
complex numbers, and MetalHLO runs on one GPU.

For the owner:

* Running MetalHLO needs a Mac and JAX 0.12; this model is tested up to
  JAX 0.10.
* Building the real-arithmetic transform and spectral convolution for the
  SFNO, behind a switch whose default keeps today's complex path.
* Whether NPU runs may use `EQX_ON_ERROR=nan`, so that a failed runtime
  check yields NaN instead of stopping the run.

## Reproduce

```bash
# through SLURM (imports JAX); exit status 1 when a target cannot run the block
python scripts/validate/stablehlo_op_census.py --block sfno --precision fp32 \
    --target metalhlo --target ane
python scripts/validate/stablehlo_op_census.py --block mpas_step_cam6 --precision fp64
```
Thirteen blocks are registered, one per table row; `--grad` lowers the
gradient instead.

The census is necessary, not sufficient: MetalHLO's text parser may still
reject a construct it lists; only a run on a Mac settles that.
