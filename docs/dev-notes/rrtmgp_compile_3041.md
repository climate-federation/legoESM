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

## Not reached

The aim was 16 GB. The scanned integrator needs 16.8 GiB (18.0 GB) and the default
one 78 GiB, so the gradient test is marked `slow` and does not run in CI. A
trace-only test guards the equation count there. For one small radiation call the
peak is higher than before.

## Tried and rejected

Sharing the gathered table rows, concatenating the minor gases, scanning over
species and fusing the sums each made the forward run 2 to 37 % slower.
