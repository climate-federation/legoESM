# Differentiable MARBL: gradients, calibration, evaluation

Analysis code for the 32-tracer MARBL biogeochemistry coupled to the legoESM
ocean (1 degree, 60 levels, OMIP/JRA55-do forcing).  Run from
/work/bb1596/b384036/b384036/bgc_grad; outputs are not tracked here.

## Scripts
- `marbl_grad1.py`   gradients through the biogeochemistry alone (no transport)
- `marbl_grad2.py`   gradients through the coupled step (physics, transport,
                     vertical mixing, sources and sinks)
- `marbl_calib.py`   one driver, several modes via METHOD=
                       lbfgs     gradient-based calibration
                       simulate  prior-predictive campaign for SBI
                       fdcheck   AD vs centred finite differences
                     Twelve parameters, including multipliers on the autotroph
                     tuple fields (PCref, alphaPI, thetaN_max, kFe, kNO3,
                     z_umax, mort, agg_rate_min), which the first parameter set
                     omitted -- they carry most of the sensitivity.
- `marbl_eval.py`    skill against the observational climatology
- `fig*.py`          paper figures

## Findings
- The MARBL port was verified against marbl-ecosys/MARBL
  `marbl_interior_tendency_mod.F90`: photosynthesis, the Geider
  photoacclimation, and compute_PAR (including the 0.02 chlorophyll floor and
  the cm->m conversion of the Morel-Maritorena coefficients) all agree.
- Coupled AD matches centred finite differences to 2.6e-7 .. 1.7e-3 over four
  orders of magnitude in gradient magnitude; value+gradient costs 2.8 forward
  runs for all twelve parameters.
- Parameter identifiability is a property of the coupled system: two
  parameters have identically zero gradients without transport and non-zero
  gradients with it.
- The 30-year spin-up ran with LEGOESM_KV=0.0 (default 1e-4) and
  KPP K_bg=1e-6 (default 1e-5).  Vertical diffusivity is ~100x too small,
  January mixed layers are ~23 m everywhere (observed 200-400 m in the
  subpolar North), surface nitrate falls to 25% of CESM2, and surface
  chlorophyll is 5x low.  `submit_marbl_mixfix.sbatch` restarts from day 10950
  with the default mixing to test this.
