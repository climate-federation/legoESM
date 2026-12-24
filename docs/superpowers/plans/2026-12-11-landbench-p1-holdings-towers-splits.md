# LandBench P1 — holdings audit, tower store, splits — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Verify what the group's cluster holdings actually contain, build the
no-gap-fill eddy-covariance target store, and freeze the train/test split.

**Architecture:** Three standalone scripts under `scripts/data/landbench/`, each with a
direct unit test on tiny synthetic inputs, each run for real only via `sbatch`.
Outputs go to `/burg/glab/projects/LandBench/` (data) and the repo (manifest, split JSON).

**Tech Stack:** Python, numpy, pandas, xarray, zarr (all already in the repo env).

**Spec:** `docs/superpowers/specs/2026-12-10-landbench-design.md`

## Roadmap (later plans, not in P1)

P2 gridded targets (0.25° daily, un-filled variants) · P3 forcing (ERA5 hourly + MSWEP
one-version correction; site met with ERA5 fill + flag) · P4 downloads (MSWEP 2000–2023,
CAMELS/Caravan/GRDC, SNOTEL, PhenoCam, CERES, MODIS LST/snow, GRUN) · P5 scoring
(error, uncertainty, diurnal, extremes, process; headline + optional panel) · P6 baselines
(TRENDY v12, legoESM land, AI baseline).

## Global Constraints

- NO gap-filled values in any target. FLUXNET: keep a value only where its `_QC == 0`
  (measured); everything else NaN. Daily/monthly FLUXNET files are never read.
- Train 2000–2014; main test years 2015–2020; late test 2021–2023 scored only on NWIS CAMELS, SNOTEL, SCAN, USCRN (changed 2026-12-17 from test 2018–2023); ~20% of sites held out, stratified by Köppen main class × IGBP.
- Benchmark period 2000–2023.
- FLUXCOM-X, GLEAM, CSIF, LCSIF, filled LAI: optional-evaluation class only.
- All real runs (audit, ingest, split draw, pytest) via `sbatch --account=glab`; login node
  only edits and submits.
- Reuse `legoesm.land.boundary_data.ec_site.is_observed` and the FLUXNET cleaning in
  `scripts/data/build_ec_gapfree_driver.py` (`_clean_fluxnet`) — promote to public if
  imported, never re-implement.
- Every artefact stamps source paths, git SHA, and run flags.
- Detail choices (thresholds, variable list, file names) = author + GLM + codex vote,
  recorded in the commit (CLAUDE.md 2026-11-03 rule).

## Review Focus

1. Same site in FLUXNET2015 and a 2025 release → overlapping years must not duplicate
   rows; later release wins per timestep, source recorded.
2. Variable with no `_QC` column (partitioned GPP/Reco) → masked by its parent NEE QC,
   never kept unmasked.
3. `-9999` sentinels and QC NaN → NaN target, never 0.
4. Site whose Köppen×IGBP stratum has 1 site → split rule still deterministic, stratum
   stays in train, logged.
5. Hourly (`HR`) vs half-hourly (`HH`) sites → time axis carries native step; no silent
   resampling.

---

### Task 1: Holdings audit

**Files:**
- Create: `scripts/data/landbench/audit_holdings.py`, `scripts/data/landbench/holdings.py`
- Create: `scripts/cluster/landbench/audit_holdings.sbatch`
- Test: `tests/scripts/data/landbench/test_audit_holdings.py`

**Interfaces:**
- Produces: `HOLDINGS: dict[str, dict]` in `holdings.py` (product → `{"glob": str,
  "class": "target"|"optional_eval"|"forcing"|"ancillary"}`, paths from spec Datasets);
  `audit_one(product: str, glob: str) -> dict` returning `{"n_files", "variables",
  "time_start", "time_end", "dt", "grid_res", "version_hint", "gapfill_hint"}`;
  output `docs/landbench/holdings_manifest.json`.

- [ ] **Step 1:** Write `test_audit_one_netcdf`: synthetic 2-file netCDF (daily, 2001–2002,
  0.25°, var `SM`) → asserts `time_start=="2001-01-01"`, `time_end=="2002-12-31"`,
  `dt=="1D"`, `grid_res==0.25`, `variables==["SM"]`. Add `test_audit_one_fluxnet_zip`:
  synthetic FULLSET zip with HH CSV → `dt=="30min"`, variables include `LE_F_MDS_QC`.
  Add `test_gapfill_hint`: filename containing `GAPFILLED` → `gapfill_hint is True`.
- [ ] **Step 2:** Run in sbatch; expect FAIL (module missing).
- [ ] **Step 3:** Implement `audit_one` (open only first+last file; zip → read CSV header
  + first/last rows). Missing glob → `{"n_files": 0}`, never raises.
- [ ] **Step 4:** Run tests; expect PASS (quote `N passed`).
- [ ] **Step 5:** Run real audit via sbatch; commit manifest + code. Report each product's
  years vs spec needs, as a table.

### Task 2: Tower target store (no gap-fill)

**Files:**
- Create: `scripts/data/landbench/build_tower_store.py`
- Create: `scripts/cluster/landbench/build_tower_store.sbatch`
- Test: `tests/scripts/data/landbench/test_build_tower_store.py`

**Interfaces:**
- Consumes: `HOLDINGS` (FLUXNET2015, AmeriFlux/ICOS/OzFlux 2025 globs).
- Produces: `measured_only(df: pd.DataFrame, var: str, qc_var: str) -> np.ndarray`;
  `merge_releases(frames: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame` (later release
  wins, adds `source` column); store `/burg/glab/projects/LandBench/towers_hh.zarr`
  dims `(site, time)`, coords `lat, lon, igbp, koppen, dt_native`.
- Target variables (vote to confirm): `LE_F_MDS, H_F_MDS, NETRAD, G_F_MDS, NEE_VUT_REF,
  GPP_NT_VUT_REF, RECO_NT_VUT_REF, SWC_F_MDS_1, TS_F_MDS_1`; GPP/RECO masked by
  `NEE_VUT_REF_QC`.

- [ ] **Step 1:** Tests: `test_measured_only_keeps_qc0` (QC [0,1,2,3,0] → values kept at
  idx 0,4, NaN elsewhere); `test_sentinel_is_nan` (-9999 with QC 0 → NaN);
  `test_gpp_masked_by_nee_qc`; `test_merge_releases_no_duplicate_times` (overlap 2014 →
  unique times, `source` = newer release); `test_hr_site_keeps_hourly_dt`.
- [ ] **Step 2:** Run in sbatch; expect FAIL.
- [ ] **Step 3:** Implement; Köppen from Beck map at site lat/lon (nearest pixel).
- [ ] **Step 4:** Run tests; expect PASS.
- [ ] **Step 5:** Real build via sbatch; spot-check 2 sites by eye against raw CSV
  (fraction QC0 per variable); commit code.

### Task 3: Daily re-aggregation from measured half-hours

**Files:**
- Modify: `scripts/data/landbench/build_tower_store.py`
- Test: `tests/scripts/data/landbench/test_build_tower_store.py`

**Interfaces:**
- Produces: `daily_from_measured(hh: xr.DataArray, min_frac: float) -> xr.DataArray`;
  store `towers_daily.zarr` + `coverage` variable (fraction measured per day).
- `min_frac` = vote (author proposes 0.8).

- [ ] **Step 1:** Tests: day with 48/48 measured → mean equals plain mean; 38/48 with
  `min_frac=0.8` → NaN; `coverage` stored exactly (38/48).
- [ ] **Step 2–4:** fail → implement → pass (sbatch).
- [ ] **Step 5:** Commit.

### Task 4: Frozen split

**Files:**
- Create: `scripts/data/landbench/make_splits.py`
- Create: `docs/landbench/splits_v1.json`
- Test: `tests/scripts/data/landbench/test_make_splits.py`

**Interfaces:**
- Consumes: tower store site coords (`koppen`, `igbp`).
- Produces: `draw_site_split(sites: pd.DataFrame, frac: float, seed: int) -> dict[str,
  list[str]]` (`{"train": [...], "test_space": [...]}`); JSON adds `test_years:
  [2015..2020]` (late_test_years [2021..2023], late_test_networks), seed, git SHA. Gridded block hold-out deferred to P2 (needs measured
  decorrelation length).

- [ ] **Step 1:** Tests: deterministic for same seed; train ∩ test empty; per stratum
  with n≥5 held-out fraction within ±1 site of 0.2; singleton stratum → train.
- [ ] **Step 2–4:** fail → implement → pass (sbatch).
- [ ] **Step 5:** Draw for real, commit JSON. Dual review (codex + GLM) on P1 diff before PR.
