# MARBL coupled to the legoESM ocean (November 2026 core)

Branch `ggn/bgc-omip-legacy-2026-11-withcesmcomparison` = `main` at 34a719ac (28 Nov 2026) + the
32-tracer MARBL port and its coupling from `ggn/bgc-tripole` + the calibration and analysis code of
`ggn/bgc-omip-legacy-2026-11` + the offline CESM2-driven model used for comparison. `main` itself
is not changed.

## What is here

| path | content | status |
|---|---|---|
| `coupled.py` | physics step + tracer transport + MARBL as one differentiable function of the MARBL parameters | tested here on CPU |
| `gradcheck_coupled.py` | reverse-mode gradients against centred finite differences, and the cost of a gradient | tested here on CPU |
| `reference/gradcheck_16x32_L10_24blocks.json` | reference output of the check below | produced here |
| `_checkout.py`, `run_here.py` | make `import legoesm` resolve to this checkout when an older one is installed in the environment | tested here against a stand-in |
| `spinup/submit_gradcheck_levante.sh` | the same check on a GPU, larger box, longer window | run on Levante (job 29367127), 12 of 12 parameters agree for four objectives; result in `reference/` |
| `spinup/submit_spinup_levante.sh` | coupled run on the eORCA1 tripole card, self-extending chain | two-link test passed on Levante (jobs 29369199 and 29369381): restart with 32 tracers accepted, 0.45 steps/s |
| `_inputs.py` | maps the NEMO input paths hard-coded in the core to `NEMO_ORCA1_INPUTS`; lists them | used by every run on Levante |
| `fig_run.py` | figures of a coupled run: global time series, maps, mean vertical profiles, zonal sections, each against the initial state | tested on synthetic files of the run's layout, not yet on a real run |
| `cesm_offline/` | MARBL driven offline by archived CESM2 circulation (`jax_offline`): spin-up, control run, ensembles, simulation-based inference, figures | ran on Levante from `/work/bb1596/b384036/b384036/jax_marbl/jax_offline` |
| `legacy/` | scripts of `ggn/bgc-omip-legacy-2026-11`, copied unchanged for reference | written for the May 2026 core; not ported |

Unit tests: `tests/ocean/unit/test_marbl.py` (the port, 17 tests) and
`tests/ocean/unit/test_marbl_coupled_gradient.py` (the coupled gradient, 4 tests, two marked `slow`).

## If an older legoesm is installed in the environment

On this core `legoesm` is a namespace package (no top-level `__init__.py`). Python prefers a regular
package of the same name found anywhere on the path, so an editable install of an older checkout
(as in `/work/bb1596/b384036/b384036/envs/legoesm_cuda`, which points at `legoesm_ggn_newcopy`)
shadows this checkout even when `PYTHONPATH` is set, and the first module that exists only here
fails with `ModuleNotFoundError`. The scripts in this folder call `_checkout.use_this_checkout()`
before importing `legoesm`; other scripts can be started through
`python experiments/bgc_marbl/run_here.py <script> <arguments>`. The environment is not modified.

## The coupled gradient check

```bash
export PYTHONPATH="$PWD/src:$(ls -d $PWD/packages/*/ | sed 's:/$::' | tr '\n' ':')$PWD"
JAX_ENABLE_X64=1 python experiments/bgc_marbl/gradcheck_coupled.py --blocks 24 --every 2 --nlev 10 --objectives chl,o2
```

A wind- and light-forced lat-lon box of the production model class (`LatLonCGridOceanModel`,
16 x 32 x 10, 4,480 wet cells, float64), 24-hour window, twelve MARBL parameters:

| objective | parameters agreeing within 1e-3 | relative error, AD against finite differences | value + gradient / forward run |
|---|---|---|---|
| mean surface chlorophyll | 12 of 12 | 1.3e-11 to 2.7e-08 | 5.7 |
| mean surface oxygen | 12 of 12 | 7.1e-10 to 4.9e-06 | 6.5 |

A five-day window (120 blocks) gave 12 of 12 for chlorophyll, NPP, export at 100 m and surface
oxygen, with relative errors up to 9.2e-06 and the same cost ratio (5.5 to 6.3).

What this does and does not show:

* The gradient runs through `_step_impl` (momentum, barotropic solve, tracer advection, implicit
  vertical mixing), `TracerTransporter.step` and `marbl_step_3d` together. MARBL does not feed
  back on the ocean in this configuration, so the physics does not depend on the parameters. What
  is verified is the path parameters -> sources and sinks -> transported tracers, with the physics
  supplying the fluxes and the diffusivity inside the differentiated function.
* It is a small box with the `minimal` physics preset, not the eORCA1 card. The tripole card adds
  TKE, sea ice and the RK3 momentum step. `spinup/submit_gradcheck_levante.sh` is the next
  size up. The production grid still has to be checked.
* Memory. A plain reverse pass keeps the ocean state and the 32 tracers of every block: the first
  GPU job (90 x 180 x 30, 240 blocks) asked for 47 GiB and stopped. `Coupled.run` now cuts the window
  into about sqrt(n) chunks of sqrt(n) blocks and rematerialises both levels, so about 2 sqrt(n)
  states are kept instead of n. Values and gradients are identical to the plain pass to 1e-16.
* Forward mode is not available through the coupled step: the core's implicit vertical solver
  defines reverse mode only (`custom_vjp`). The script reports this instead of failing.
* The cost ratio is measured on CPU at a size where compilation overheads matter. The legacy branch
  measured 2.8 for twelve parameters on a GPU at 1 degree.

## What the move to the November 2026 core changed

Three things broke or were wrong when the MARBL port met the current core. All are fixed on this
branch, and the first two also affect `ggn/bgc-tripole`:

1. **Pressure unit in the in-situ temperature.** `legoesm.ocean.eos.potential_temperature` takes
   pressure in dbar. The port called it with bar (`marbl/interface.py`), so the conversion from
   potential to in-situ temperature used a pressure ten times too small. The effect is confined to
   the carbonate chemistry at depth (the conversion is about 0.4 degC at 4 to 5 km).
2. **`constants.kappa_vk`** no longer exists on main (`kappa_von_karman` does). The NHx surface
   emission in `marbl/surface.py` failed at the first MARBL step.
3. **`constants.M_C`.** The port re-defined the shared carbon molar mass as 12.01 after main's
   12.011, silently changing it for every component. The re-definition is removed.

Also: `vmix_K_v` and main's new `tbudget` are both diagnostic restart slots (union kept), and the
restart round-trip test skips `vmix_K_v` like `tbudget`.

Carried over unchanged and still open: the legacy check of the fluoride constant expects the
total-scale value (-6.09) while the solver returns -5.80; it is kept as an expected failure
(`test_kf_matches_doe_check_value`).

## The coupled spin-up: cost before anything else

`ggn/bgc-tripole` measured, on one A100 at eORCA1 L75 with dt = 150 s: physics 0.65 steps/s
(0.28 simulated years per day), MARBL at `--bgc-every 4` about 15% on top. That is roughly
**100 GPU-hours per model year**. An 8-hour job advances about one model month.
Measured on this branch on Levante (gpu partition, fp64, this card, job 29368720): **0.44 steps/s**,
so 22 minutes per model day and about **130 GPU-hours per model year**; a 20-day link takes about
7.5 hours.

So a multi-decade coupled spin-up is not affordable at this time step. The realistic options are:

* the Phase-1 time step of 1,200 s once the card runs stably there (about 13 GPU-hours per year),
* several GPUs (`--n-gpus`, the SPMD lane of `run_omip_core2.py`),
* an offline spin-up: archive the legoESM circulation, drive MARBL with it (the machinery in
  `cesm_offline/` does this for CESM2 circulation at 0.16 GPU-hours per model year), then continue
  online. This is the route the UQ-OCEAN proposal describes (T3.3).

`spinup/submit_spinup_levante.sh` therefore defaults to one link of 20 model days (`TARGET_DAYS=20`). Its
physics card and input paths are those of the earlier chain on Levante
(`/work/bb1596/b384036/diffESM/runs/step3c/env.sh`), flag for flag. It checks that every input
file exists before it starts, keeps one restart and one full 32-tracer state per link, and refuses
to start if `LEGOESM_KV` or `LEGOESM_KPP` are exported (the 30-year legacy spin-up ran with a
vertical diffusivity about 100 times too small because of them). The header gives the two-day test
and the one-year command.

The core names several NEMO input files (`domain_cfg.nc`, runoff, chlorophyll climatology,
geothermal heat flux, remapping weights) by their absolute path on the developers' cluster, and
only some have a command-line option. The job sets `NEMO_ORCA1_INPUTS` and `run_here.py` maps that
directory to it without editing the core (`_inputs.py`). To see every such file and whether it
exists, on a login node:

    NEMO_ORCA1_INPUTS=/work/bb1596/b384036/diffESM/data/nemo_orca1_inputs python3 experiments/bgc_marbl/_inputs.py

## Comparison with CESM2

`cesm_offline/` holds the offline model and its results pipeline. What it established (November
2026, on Levante):

* control run with CESM2 parameter values, 1 degree, full depth, 250 years of spin-up: surface
  chlorophyll reproduced, interior oxygen too low (97 against 146 mmol m-3 at 500 to 1,000 m),
* 2,048 simulations at 4 degrees varying ten ecosystem parameters: no parameter set gives both the
  observed chlorophyll and the observed interior oxygen; six of ten parameters are constrained,
* parameters inferred at 4 degrees lower the 4-degree misfit by 24% and raise the 1-degree surface
  misfit by 27%: they absorb the errors of the circulation they are fitted under.

The comparison this folder is meant to make next: the same MARBL, the same parameters, once on
CESM2's archived circulation (`cesm_offline/`) and once on the legoESM ocean (`coupled.py` and the
spin-up), to separate what the circulation does to oxygen from what the ecosystem does.
