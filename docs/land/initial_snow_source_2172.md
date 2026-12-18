# Initial snow source (#2172 / B5)

Owner-approved B5 option 1 retains the offline land spin-up's snow. No ERA5
snow graft, production default change or initial water/heat source is authorized
by this unit. ERA5 soil temperature initialization does not imply ERA5 snow
initialization.

The snow-budget instrument in `scripts/validate/amip_bias/arctic_snowfall_bound.py`
compares **daily means**, including its first day. Its first value is not the
state loaded before the first step. Its centre-to-centre residual is not an
initialization budget, and the ERA5 residual can include assimilation effects.
The reported daily-mean snow discrepancy remains open.

## Loaded-state check

`tests/unit/test_multilayer_land_driver.py::test_land_ic_path_overrides_cold_start`
exercises the real driver startup with synthetic surface loaders and a saved,
nonuniform snowpack distinct from cold start. It checks per-column SWE [kg/m2]
and age [s], alongside the existing soil/skin checks. At initialization there
is no integrated snow flux: `loaded SWE - saved SWE = 0` in every column.
This checks the startup handoff, not Arctic snow skill or time-step closure.
No physics, storage schema, or temperature/energy update is changed here.

The failure control removes only `snow_depth` from the restart graft. The
extended integration assertion must fail; the earlier soil-only assertion
must still pass; restoring the graft must pass again. Exactly representable
snow/age values avoid making this handoff test a storage-rounding tolerance.

## Historical evidence limitation

`jan1979_main1101/experiment_config.json` and the original
`slurm-28641785.out` identify the land initial state as:

```
/work/bb1596/b309178/diffESM/legoesm_ap_main/data/lmip_soil_ic/soil_ic_mpas6_era5T_19790101.npz
```

That file is unavailable at the recorded path in this workspace. The run
manifest's dataset-provenance list does not record a land-IC content hash.
Similarly named files elsewhere therefore cannot establish the historical
loaded inventory without an independent identity check. The loaded Arctic
initial-state deficit remains **UNMEASURED**. Later restart checkpoints and
first-day means cannot supply the missing initial snapshot.

To finish that scientific check, recover an authenticated initial archive or
pre-step snapshot and compare it with ERA5 at the matching instant, grid and
mask. Until then retain spin-up snow, and do not interpret daily-mean snow as
proof that initialization is the cause.
