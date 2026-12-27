# LandBench P4c — Earthdata downloads — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Download MODIS albedo, LST, snow cover aggregated at download to the 0.25° ERA5 land grid (good-QC mean +
count), CERES SYN1deg-Day (native 1°, land cells) and OCO-2 Lite SIF with an Earthdata login, with provenance, at
minimal storage.

**Architecture:** One script per product family under `scripts/data/landbench/download/`, reusing `_common.py`
(`fetch`, manifests, batch sidecars). Granule lists from NASA CMR (anonymous search API); file GET with the
Earthdata login in `~/.netrc` (never in code, logs, manifests or sbatch files). Each granule: download to a
temp file → extract the listed fields as served (no rescale, no QC masking) → write into a per-product store →
record provenance → delete the raw file. Runs only via sbatch `--account=glab`.

**Spec:** `docs/superpowers/specs/2026-12-10-landbench-design.md`
**Source survey:** `/burg/glab/users/pg2328/landbench_inv/sources_p4.md`, `sources_p4b.md`

## Global Constraints
- User 2026-12-14 (supersedes native 0.05°): "use a lot less data"; gridded targets aggregated at download to the
  0.25° ERA5 land grid; albedo BIWEEKLY 2D, LST and snow native daily; MCD43C3 SHORTWAVE only (BSA, WSA).
- User 2026-12-16: per 0.25° cell store the GOOD-QC MEAN + COUNT of pixels used; no good pixel = missing (no fill);
  raw QC bits not kept. Raw files deleted after extraction. CERES target = `CER_SYN1deg-Day_Terra-Aqua-NOAA20` Edition4B (daily, 1°); no EBAF.
- Collections (CMR, verified 2026-12-14): MCD43C3 061 (C2532068039-LPCLOUD), MOD11C1 061 (C2565788888-LPCLOUD),
  MYD11C1 061 (C2565794038-LPCLOUD), MOD10C1 61 (C3044686669-NSIDC_CPRD), MYD10C1 61 (C3091262825-NSIDC_CPRD),
  OCO2_L2_Lite_SIF 11r (C2248652649-GES_DISC), CER_SYN1deg-Day_Terra-Aqua-NOAA20 Edition4B. Period 2000-01-01..2023-12-31
  clipped to each product's start.
- Means stored in the product's own integer codes + scale/offset/fill (attrs); no gap filling ever.
- Credentials: only via `~/.netrc` (mode 600). A test asserts no credential string or `.netrc` content is written.
- Quota: after the first full year of each product, stop and report measured bytes/year before the rest.
- Every new .py gets a direct test (mocked HTTP + a tiny synthetic HDF/NetCDF fixture). No python on the login node.
- Reviews: codex AND GLM on every task and every fix round. Detail choices: author+GLM+codex majority.

## Voted detail choices (author / GLM / codex, 2026-12-14)
- V1 MODIS land mask (a, 2-1; GLM b), registration amended by vote B3 (author/codex, GLM absent, 2026-12-14): the
  ERA5 store's land cells (lsm>0 at 0.25°, same rule as the ERA5 store), each ERA5 cell = grid point ± 0.125° (polar
  cells clipped at ±90°; ERA5 lon 0..359.75). A MODIS 0.05° cell (row 0 = 90..89.95 N, col 0 = 180..179.95 W) is kept
  if it overlaps with positive area ANY ERA5 land cell; longitude wrapped. ERA5 cell edges sit at ±0.125°, so every
  5th MODIS row/column straddles two ERA5 cells (no exact "25 sub-cells"). CERES 1°: same rule, a 1° cell is kept if
  it overlaps with positive area any ERA5 land cell. Tested on straddling rows/cols, the dateline and the poles.
- V2 fields (list kept, names corrected on a real granule; amended by votes B1/B2, author/codex, GLM absent,
  2026-12-14, after the 2003-07 granules showed BRDF_Quality and Clear_sky_days/nights absent): MCD43C3
  Albedo_BSA/WSA_{shortwave,vis,nir}, Albedo_Quality, BRDF_Albedo_Uncertainty, Percent_Snow, Percent_Inputs,
  Local_Solar_Noon (store attr notes the 16-day retrieval window centred on the nominal day; nominal day = title
  AYYYYDDD, CMR time_start is the window start). M[OY]D11C1 LST_Day_CMG, LST_Night_CMG, QC_Day, QC_Night,
  Day_view_time, Night_view_time, Day_view_angl, Night_view_angl, Percent_land_in_grid (raw bit fields; same names on
  both sensors). M[OY]D10C1
  Day_CMG_Snow_Cover, Day_CMG_Clear_Index, Day_CMG_Cloud_Obscured, Snow_Spatial_QA (special codes kept). CERES
  SYN1deg-Day: adjusted surface SW down/up and LW down/up, all-sky and clear-sky (exact variable names and clear-sky
  definition recorded from the granule; check one granule = one day before assuming it). OCO-2: land soundings with
  sounding ID, time (units/calendar kept), lat, lon, SIF_740nm/757nm/771nm and their uncertainties, Daily_SIF_740nm,
  Quality_Flag, cloud flag, IGBP index, footprint vertices (order kept) — exact case-sensitive group paths from the
  granule. Any listed field absent → STOP and report.
- V3 format (kept + ownership): MODIS + CERES zarr `(time, cell)` per product/sensor, 1-day chunks, zstd, `day_status`
  uint8 (0 unwritten, 1 ok, 2 granule absent after a COMPLETE CMR search); array jobs own disjoint whole chunks incl.
  the status chunks (status array chunked to match each job's range); write order data → provenance → status. OCO-2
  monthly NetCDF published atomically (temp + rename).
- V4 duplicate granules for one day (a, unanimous): raise, listing both titles, granule IDs and production timestamps;
  repeated search records of one granule ID are not duplicates.

## Voted aggregation choices (author / GLM / codex, 2026-12-16; supersede V1 0.05° subset and V2 MODIS field lists)
- A1 MCD43C3 good = Albedo_Quality <= 1 (b/b/b). Fields: Albedo_BSA_shortwave, Albedo_WSA_shortwave (each: mean, count).
- A2 M[OY]D11C1 good = QC bits0-1 in {00,01} AND bits6-7 (LST error) == 00 i.e. <= 1 K (author b, codex b, GLM c).
  Fields: LST_Day_CMG with QC_Day, LST_Night_CMG with QC_Night (each: mean, count).
- A3 M[OY]D10C1 good = Snow_Spatial_QA <= 1 AND Day_CMG_Clear_Index >= 80 (a/a/a); valid snow value 0..100 only.
  Field: Day_CMG_Snow_Cover (mean, count).
- A4 pixel → 0.25° cell by pixel CENTRE, exact ties → north/east cell, integer index arithmetic (b/b/b). Only cells in
  the ERA5 store's land set kept (same cell order as the ERA5 store).
- A5 albedo biweekly = SAMPLE the daily MCD43C3 granule of the period's middle day; periods 14 days fixed from
  2000-01-01, middle day = start + 7 (b/b/b); period with no granule → status 2.
- A6 means stored int16 in the product's own scale/offset, rounded half away from zero; count uint16 (a/a/a).
- A7 CERES SYN1deg-Day kept at native 1°, only 1° cells overlapping any ERA5 land cell (a/a/a; = V1 CERES rule).
- A8 any count >= 1 reports a value; count stored for scorer thresholds (a/a/a).

## Voted Task 1b implementation choices B1-B5 (2026-12-16, author/GLM a, codex not polled; B3 codex finding refuted by measurement)
- B1 good pixel also needs value != SDS _FillValue and inside the SDS valid_range (LST fill 0 carries QC 0).
- B2 biweekly time coordinate = the sampled middle day; axis = middle days >= collection start and <= 2023-12-31.
- B3 snow Day_CMG_Clear_Index >= 80 as voted, no <= 100 cap (measured: 0 of 88.7M good-QA snow pixels in 31 days
  of 2003-07 have Clear_Index > 100).
- B4 a mean outside int16 or a count outside uint16 raises.
- B5 Antarctica (Snow_Spatial_QA 252) never yields a snow value under A3.

## Voted Task 2 choices C1-C3 (2026-12-16)
- C1 CERES clear-sky = the `clr` fields only (adj_clr_*; not pristine / allnoaero) (a/a/a). CERES collection
  CER_SYN1deg-Day_Terra-Aqua-NOAA20 Edition4B = C3880454279-LARC_CLOUD (CMR 2026-12-16, start 2000-03-01).
- C2 data links ending .met are ignored; still exactly one data link required (author a, GLM a, codex b).
- C3 OCO-2 day = YYMMDD in the file name (a/a/a). OCO-2 BLOCKED: GES DISC returns 401 after a successful URS
  login (app not authorized in the Earthdata profile; user action).

## Review Focus
1. Earthdata redirect/auth failure returns an HTML login page with HTTP 200 → detected, never parsed as HDF.
2. Granule absent for a day (known MODIS outages) → `day_status` 2, listed, never zero-filled.
3. Interrupted job → resumes from `day_status`; temp raw file never left behind as data; raw deleted only after
   the day's store write and status commit.
4. HDF fill / scale attributes differ between granules → raise (stores keep one scale per field).
5. CMR returns two granules for one day → raise (V4); CMR paging complete before any day gets status 2; transient
   CMR/HTTP failures retried, never turned into status 2.
6. Raw dtype/signedness/fill/scale read with automatic decoding OFF (HDF4 via pyhdf or the repo's reader, NetCDF with
   mask_and_scale=False) and identical across granules; raw-to-store parity checked on fill, QC bits, coastal cells.
7. Credentials never appear in logs, manifests, exceptions or redirect URLs; truncated payload detected before extraction.
8. OCO-2: daily counts total / kept / water / unknown-IGBP logged; IGBP water and unknown codes verified on a granule.
9. Quota: before full runs, budget all MODIS streams + CERES + OCO-2 + peak temp space at the planned array concurrency.

---

### Task 1: shared Earthdata helpers + MODIS CMG stores (MCD43C3, MOD/MYD11C1, MOD/MYD10C1)
**Status 2026-12-16:** helpers + native 0.05° stores done (fd661d1ace..e9a207e53a), unreviewed. REWORK (Task 1b):
replace the 0.05° subset by A1-A8 aggregation; store `(time, cell)` over the ERA5 land cells, chunks as V3 (1 time step per chunk);
tests add: QC masks per product (bit patterns), centre/tie
assignment on a straddling row and the dateline, mean rounding half away from zero, count, zero-good → fill,
biweekly middle-day selection. Then codex + GLM review on fd661d1ace..HEAD.
**Files:** `scripts/data/landbench/download/earthdata.py` (CMR granule search, authenticated fetch via `_common.fetch`
with netrc session), `scripts/data/landbench/download/modis_cmg.py`, `scripts/cluster/landbench/earthdata.sbatch`,
test `tests/land/unit/landbench/test_earthdata.py`.
**Interfaces:** `cmr_granules(concept_id, start, end) -> list[dict(title, url, size_mb, day)]`;
`modis_cmg.run(product, store, start, end, keep_raw=False)`; store path `/burg/glab/projects/LandBench/raw/modis_cmg/<SHORTNAME>.zarr`.
- [ ] Step 1: fetch one granule per product via sbatch, print SDS names/dtypes/attrs; confirm V2 names.
- [ ] Tests: CMR paging; HTML-200 login page rejected; duplicate-day granules raise; absent day → status 2;
      resume skips status-1 days; raw temp deleted after commit; differing scale attr raises; no credential in outputs.
- [ ] Implement; smoke one month per product via sbatch; compare 3 cells against the HDF directly.
- [ ] One full year per product → report bytes/year → full run (array by year).

### Task 2: CERES SYN1deg-Day and OCO-2 Lite SIF
**Files:** `scripts/data/landbench/download/{ceres_syn1deg,oco2_sif}.py`, tests in `tests/land/unit/landbench/test_earthdata.py`.
**Interfaces:** reuse `earthdata.cmr_granules`; CERES store `/burg/glab/projects/LandBench/raw/ceres_syn1deg_day.zarr`;
OCO-2 `/burg/glab/projects/LandBench/raw/oco2_sif/oco2_LtSIF_<YYYYMM>.nc`.
- [ ] Step 1: one granule each; confirm V2 names.
- [ ] Tests as Task 1 plus: OCO-2 water soundings dropped by IGBP rule only; sounding count per day recorded.
- [ ] Implement; smoke one month each; full run via sbatch.
