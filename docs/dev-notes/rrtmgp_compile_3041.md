# RRTMGP: memory needed to compile a gradient (#3041)

Differentiating a one-step spectral rollout with RRTMGP took about 110 GB to
compile (figure from the issue, not measured again). Most of the graph is the
gas-optics table lookup and its adjoint.

## What changed

- One radiation call computes each gas amount, interpolation index and weight
  once. Absorption, Planck fraction and Rayleigh scattering share them.
- The adjoint recomputes the interpolated table rows instead of storing them.
- Table values, the order of the sums, the smoothing branch and all defaults are
  unchanged. Nothing is cached between calls.

## Measured

CPU node, double precision, JAX 0.10.2, one process. Peak memory is the process
maximum, tracing included.

| One-step rollout, T10, 3 levels, value and gradient | equations | compile | peak memory |
|---|---:|---:|---:|
| `ssp_rk3_scan`, before | 161,137 | not measured | not measured |
| `ssp_rk3_scan`, after | 93,660 | 714 s | 16.8 GiB |
| `ssp_rk3` (default), after | 254,442 | 829 s | 78.3 GiB |

| One radiation call, 2 columns, 3 levels | before | after |
|---|---:|---:|
| equations, forward | 42,290 | 20,723 |
| equations, value and gradient | 64,416 | 37,691 |
| compile, value and gradient | 508 s | 438 s |
| peak memory, value and gradient | 3.0 GiB | 4.3 GiB |
| run time, value and gradient | 10.8 ms | 8.2 ms |

Forward run time at 256 columns and 32 levels: 1.003 times the old code; the old
code against itself gives 1.001. No GPU was measured.

## Few columns

With at most 32 columns and 32 levels, the gradient of one radiation call took 6 min to
compile; with more of either it took 1 min, and the radiation alone 6 s at every size.

- Reverse mode adds the contributions of all bands to one input as one chain. XLA's CPU
  backend fused the chain into a single kernel of 6,541 operations.
- A closing sum over at most 32 columns and 32 levels is fused into the same kernel. XLA's
  fusion pass then recounts the kernel for each of about 1,100 inputs, over and over
  (226 s), and LLVM needs 103 s for the kernel. A larger sum is split first and stays out.
- Now every band group has its own reference to the inputs (`gas_optics._fan_out`). Reverse
  mode joins the ten parts with a concatenation, which XLA does not fuse, and adds them
  once. The largest kernel has 592 operations.
- A plain stack or split does not help (482 s): XLA turns a sum over a stack back into the
  chain.

| Value and gradient of one call, 3 layers, JAX 0.10.0 | before | after |
|---|---:|---:|
| compile, 1 to 32 columns | 332 to 393 s | 15 to 19 s |
| compile, 64 and 256 columns | 56 to 79 s | 16 to 18 s |
| peak memory, 2 columns | 3.7 GiB | 1.6 GiB |

Values are the same bit for bit; gradients differ by at most 1.3e-15 relative.

## Not reached

The aim was 16 GB. The scanned integrator needs 16.8 GiB (18.0 GB) and the default
one 78 GiB, so the gradient test is marked `slow` and does not run in CI. A
trace-only test guards the equation count there. For one small radiation call the
peak is higher than before.

## Tried and rejected

Sharing the gathered table rows, concatenating the minor gases, scanning over
species and fusing the sums each made the forward run 2 to 37 % slower.
