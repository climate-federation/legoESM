# jax_offline — offline global biogeochemistry in JAX

CESM2 circulation (monthly U, V, T, S, mixed-layer depth) moves the 32 MARBL
tracers; the legoESM JAX MARBL computes sources and sinks. Everything is
differentiable with respect to the MARBL parameters.

Lives in `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/`.

| File | What it does |
|---|---|
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/transport.py` | Flux-limited advection, horizontal diffusion, implicit vertical mixing — port of the operators in `/work/bb1596/b384036/b384036/CESM_1dcolumn/marbl_global.py` |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/model.py` | Model step (transport → ecosystem → deep restoring → mixing), time loop, checkpointed reverse mode |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/build.py` | Grid, mask, forcing, initial state and dust from the NumPy model; imports legoESM from `/work/bb1596/b384036/diffESM/legoesm_main_nov10` |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/cost.py` | The calibration cost of `/work/bb1596/b384036/b384036/CESM_1dcolumn/calibrate_global.py` in JAX; the 12 parameters and their bounds |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/test_transport.py` | JAX transport vs NumPy transport, cell by cell |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_global_jax.py` | Spin-up and transient simulation |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/check_gradient.py` | Reverse-mode gradients of a 3-D window vs finite differences |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/calibrate_jax.py` | L-BFGS-B calibration with reverse-mode gradients (twin or observations) |
| `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_spinup_gpu.sh`, `run_gradient_gpu.sh`, `run_calibrate_gpu.sh` | SLURM jobs (partition `gpu`, account `bb1596_gpu`) |

Output goes to `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/`,
logs to `/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/`. Nothing is
written into `/work/bb1596/b384036/b384036/CESM_1dcolumn/output/` except the
forcing cache the NumPy model creates itself when a year is missing.

## Conventions

* State: `(tracer, z, y, x)`, mmol m-3, iron-like tracers (Fe, Lig, spFe,
  diatFe, diazFe) in umol m-3, time in days — identical to the NumPy model,
  so restarts are interchangeable (`--init numpy`).
* Parameters are the CESM2.1 defaults of `MarblConfig`. The fitted NumPy
  parameters (`/work/bb1596/b384036/b384036/CESM_1dcolumn/output/params_p_fit3.json`)
  belong to a different formulation and are not used.
* Ecosystem time stepping: forward Euler in `--bgc-substeps` sub-steps of at
  most 2.4 h (2 at dt = 0.2 d, the 1 degree default; 4 at 0.4 d). Losses are applied as
  `c / (1 + dt * loss / c)` (`--positive patankar`, the default), which keeps
  tracers positive without clipping. With clipping (`--positive clip`, what
  the NumPy model does) ammonium in bloom cells overshoots zero and is cut
  off; the model output then has small jumps as a function of the parameters
  and gradients over windows longer than about 5 days no longer match finite
  differences. The smooth update does not conserve mass exactly when it acts
  (neither does clipping): check the nitrogen inventory in long runs.
* pH solver: 50 iterations (`--n-iter`). It converges like bisection; with 30
  the surface pCO2 has jumps of 6e-5 ppm, enough to spoil finite differences.
* Gas exchange uses a constant 7 m/s wind and no sea-ice cover, light is
  attenuated under ice, sediment iron is 2e-3 umol m-2 d-1 into the bottom
  cell — the NumPy model's choices (`Settings` in `model.py`).
