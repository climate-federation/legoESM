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

## One long chain in reverse mode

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

CPU node, double precision, JAX 0.10.0:

| Value and gradient | before | after |
|---|---:|---:|
| one call, 3 layers, 1 to 32 columns: compile | 332 to 393 s | 15 to 19 s |
| one call, 3 layers, 64 and 256 columns: compile | 56 to 79 s | 15 to 18 s |
| one call, 3 layers, 2 columns: peak memory | 3.7 GiB | 1.6 GiB |
| one-step rollout, T10, 3 levels, `ssp_rk3_scan`: compile | 793 s | 107 s |
| the same rollout: peak memory | 12.0 GiB | 3.0 GiB |
| the rollout with `ssp_rk3` (default): compile | 829 s (JAX 0.10.2) | 142 s |
| the same rollout: peak memory | 78.3 GiB (JAX 0.10.2) | 7.4 GiB |
| one call, 32 layers, 256 columns: run time | 1 | 0.98 |

The run time is the median of 150 alternating pairs (95 % interval 0.974 to 0.996); the old
code against itself gives 1.006. JAX 0.10.2 with two cores, as in CI: the rollout compiles in
155 s and peaks at 5.3 GiB (16.8 GiB above).

Values are the same bit for bit, and the compiled forward program has the same operations.
Gradients differ by at most 9e-15 relative. No GPU was measured.

Both integrators are now below the aim of 16 GB. The rollout gradient test and the
finite-difference test of the radiation gradient run in CI again.

## Tried and rejected

Sharing the gathered table rows, concatenating the minor gases, scanning over
species and fusing the sums each made the forward run 2 to 37 % slower.
