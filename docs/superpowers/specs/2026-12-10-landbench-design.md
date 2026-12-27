# LandBench — dataset design

Status: draft for user approval, 2026-12-10. Scope of this doc: dataset selection
and benchmark protocol only. No code yet.

## Intent

A WeatherBench-style benchmark for land surface models (LSMs) and AI land models,
going well beyond ILAMB. Used to **evaluate** and potentially **train** models, so it
must ship forcing and targets aligned, with fixed train/val/test splits.

ILAMB gaps LandBench closes:
- no train/test splits, no aligned forcing (cannot train or fairly compare AI models);
- mostly monthly/climatological scoring (no sub-daily, no extremes);
- single obs product per variable in most scores (no observational uncertainty);
- bias/RMSE-centric (few process / functional-relationship scores).

## Goals / non-goals / anti-goals

Goals
- Task 1: **forced simulation** — met forcing in → land fluxes and states out.
- Point (eddy covariance and in-situ) AND gridded remote-sensing targets.
- Same protocol scores physics LSMs and AI models.
- Reuse group data already on Ginsburg; download only gaps.

Non-goals (v1)
- Forecast task (init from observed state, predict days–months) — later phase.
- Coupled land–atmosphere evaluation.
- 0.1° / hourly gridded product.

Anti-goals (failure even if it "works")
- Train/test leakage (spatial autocorrelation, overlapping years, or forcing
  products that assimilated the targets — see open item O3).
- Mixed sources inside one variable's test window.
- Scores that reward one model class's artefacts (e.g. point-wise metrics
  punishing spikes while ignoring diurnal shape).

## Decisions (user, 2026-12-10)

| Item | Decision |
|---|---|
| Task | Forced simulation first; forecasting later |
| Gridded targets | 0.25°, daily, global land, 2000–2023 |
| ERA5 storage | Land points only (~2 TB), user 2026-12-12 |
| Forcing | ERA5 hourly 0.25° (native grid), precip bias-corrected to MSWEP; AI models get same forcing (hourly or daily mean) |
| Split | Space+time blocks: train 2000–2014, main test years 2015–2020, late test 2021–2023 scored only on the US point networks that keep reporting (NWIS CAMELS, SNOTEL, SCAN, USCRN) (user 2026-12-17; measured station counts: Caravan ends 2018, towers 212→73 over 2019–2023); ~20% sites/regions held out, stratified by Köppen climate × PFT; scored separately as new-time / new-place / both |
| MSWEP gap | Download 2021–2023 (cluster copy ends 2020) |
| Precip reference | MSWEP kept (prefer V3 hourly 0.1°, one version 2000–2023). PARDIG-LR rejected: fails ≤10% annual-total agreement vs MSWEP outside gauge-dense regions (tropics, Alps, Rockies); probe `scripts/validate/landbench/compare_pardig_mswep.py` on branch feat/landbench-pardig-check, magnitudes HOLD per codex+GLM (user 2026-12-12) |
| Missing datasets | Download all listed gaps in v1 |

Sites use **site-observed met** as forcing (FLUXNET-style), gridded runs use ERA5+MSWEP.
(Claude's call — matches PLUMBER2 practice; flag if not wanted.)

## Datasets

Paths are group holdings found 2026-12-10 by directory-name search only
(inventory list: `/burg/glab/users/pg2328/landbench_inv/`). **Contents, versions
and year coverage NOT yet verified** — first build step.

### Forcing
| Dataset | Use | Source |
|---|---|---|
| ERA5 hourly 0.25° | gridded forcing | group ERA5 holdings (several users) + CDS for gaps |
| MSWEP | precip bias correction | `projects/ET_proj/MSWEP` (1979–2020) + download 2021–2023 |
| Tower met (FLUXNET/AmeriFlux/ICOS/OzFlux) | site forcing | see point targets |

### Point targets
| Dataset | Variables | Source |
|---|---|---|
| FLUXNET2015 | LE, H, Rn, G, NEE, GPP, Reco, half-hourly | `users/jf3423/data/FLUXNET2015`, `projects/canopy_scale_Vcmax25/data` |
| AmeriFlux / ICOS / OzFlux 2025-04 releases | same, newer years (enable 2015–2020 test) | `users/jf3423/data/{AMERIFLUX,ICOS,OZ}_20250415*` |
| SAPFLUXNET | sap flow (transpiration) | `projects/SAPFLUXNET` |
| ISMN | in-situ soil moisture | `users/wz2481/*/ismn` |
| CAMELS / Caravan / GRDC | catchment streamflow | **download** |
| SNOTEL | SWE, snow depth | **download** |
| PhenoCam | canopy greenness / phenology dates | **download** |

### Gridded targets (regridded conservatively to 0.25° daily where native finer)
| Group | Products | Source |
|---|---|---|
| ET | GLEAM, FLUXCOM-X, MOD16 | `users/jf3423`, `users/rg3390`; MOD16 in repo `data/obs_ilamb` |
| Carbon | FLUXCOM-X GPP/NEE; CSIF, LCSIF; TROPOMI SIF | `users/{jf3423,al4385,rg3390,os2328}`; TROPOMI in repo `data/obs_sif` |
| Soil moisture | SMAP, ESA-CCI SM | `users/os2328/data` |
| Vegetation | MODIS LAI/FAPAR/albedo; VODCA + GLAB VOD | `users/{rg3390,os2328}` |
| Water storage | GRACE/GRACE-FO | `users/jf3423/data/GRACE` |
| Snow | MODIS snow cover | **download** (check MODIS holdings first) |
| Radiation | CERES | **download** |
| Land surface temp | MODIS LST (+ geostationary for diurnal, later) | **download** |
| Runoff | GRUN | **download** |
| Biomass / structure | ESA-CCI biomass, GEDI L2A/L4B | `users/rg3390/data` |

Each variable scored only over years its product covers (SMAP from 2015, TROPOMI
from 2018, GRACE from 2002, ...).

### Ancillary
Köppen (Beck) map `users/jf3423/data/Beck_KG*`; MODIS land cover; soil/surface data
from repo `data/legoesm_surfdata_c260716.nc`.

### Baselines
- TRENDY v12 (`users/jf3423/data/TRENDYv12.zip`) — physics-LSM reference scores.
- legoESM land model run with the same forcing.
- Simple AI baseline (e.g. per-site LSTM) — builder's call on architecture.

## Scores

1. **Error**: bias, RMSE, anomaly correlation, KGE (runoff), seasonal-cycle phase/amplitude.
2. **Observational uncertainty**: where ≥2 products exist, score relative to the
   inter-product spread.
3. **Sub-daily** (sites): mean diurnal cycle per season.
4. **Extremes**: drought-event response (2003 Europe, 2012 US, 2018 Europe — 2003/2012
   are training years, used for evaluation diagnostics only; 2018 is a test year).
5. **Process / functional**: evaporative fraction vs soil moisture, GPP vs VPD,
   Budyko curve, snowmelt timing.

Each score reported separately for new-time / new-place / both splits.

## Format and location (Claude's call)

- Zarr, CF conventions, one store per variable group; sites as `(site, time)`.
- Build scripts: `scripts/data/landbench/`; data: `/burg/glab/projects/LandBench/`.
- Every build step stamps source path, version, git SHA.

## Builder-check decisions (user, 2026-12-10)

| Item | Decision |
|---|---|
| Inputs / initial state | Allowed: met forcing, CO₂, land cover, soil maps. Physics LSMs spin up to equilibrium before 2000. AI models MAY additionally ingest observed targets from past days (never same-day or future; never in held-out regions/sites) |
| Products derived from towers/reanalysis (FLUXCOM-X, GLEAM) | OPTIONAL evaluation only — never training targets, NOT in the headline score; reported as a separate reference panel |
| Headline | One overall score, equal weight per variable group, plus full per-variable breakdown |
| Release | Internal v1; public later after per-dataset licence check |

## No gap-filled data (user, 2026-12-10, HARD)

No gap-filled values in any target product. Consequences:
- Towers: measured half-hours only (FLUXNET `_QC = 0`). Daily/monthly FLUXNET files
  are built from gap-filled half-hours → NOT used; daily values re-aggregated from
  measured half-hours with a minimum-coverage rule (threshold = detail vote).
- Gridded: use the un-filled variant of each product (e.g. ESA-CCI SM COMBINED, not
  its GAPFILLED release; GRACE/GRACE-FO 2017–18 gap left empty; MODIS with QC masks,
  no smoothed/filled LAI).
- Missing values are NaN in the store and excluded from training loss and scores.
- Tower GPP/Reco (model-partitioned from NEE): headline targets, kept only where
  NEE_VUT_REF_QC == 0 (user, 2026-12-11).
- Tower carbon (NEE/GPP/Reco) is scored on half-hourly measured values; daily carbon
  only where the day/night coverage rule passes (~1.8% of site-days) (user, 2026-12-12).
- Rule covers TARGETS. Site met forcing gaps are filled from ERA5 at the site
  (LSMs need continuous forcing); filled steps flagged in the store.
- Reconstructed / gap-filled products (CSIF, LCSIF, smoothed or filled LAI) kept as
  OPTIONAL evaluation only, same class as FLUXCOM-X and GLEAM: no training, not in
  the headline score, reference panel. Training/headline targets for SIF = TROPOMI,
  OCO-2; for LAI = QC-masked MODIS.

## Builder-check calls (Claude's, 2026-12-10 — flag any to change)

- MSWEP: whole 2000–2023 at ONE version (re-download), not old copy + new tail;
  bias-correct ERA5 hourly precip by daily ratio scaling.
- Variables whose record starts inside the test window (SMAP from 2015, TROPOMI SIF from 2018) are
  evaluation-only; split is not moved for them.
- Gridded spatial hold-out: contiguous blocks, block size set from measured error
  decorrelation length (not guessed); held-out blocks hidden for ALL years.

## Open items

- O1. Verify contents/coverage/version of every cluster holding (first step).
- O2. Exact held-out site/region list — generated by stratified draw, frozen, committed.
- O3. Leakage audit: FLUXCOM/GLEAM/ERA5 ingest some targets (e.g. FLUXCOM trained on
  FLUXNET towers). Mark such products "not independent" for overlapping sites.
- O4. Licensing if released publicly (MSWEP, some tower data have redistribution limits).
