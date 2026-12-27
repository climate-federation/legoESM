# LandBench P4a — open (no-account) downloads — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Download every LandBench input reachable without an account, raw, with provenance.

**Architecture:** One script per source under `scripts/data/landbench/download/`, each idempotent
(skip existing, verify size/checksum, `.part` then atomic rename), each with a direct unit test on
mocked responses, each run only via `sbatch`. Data to `/burg/glab/projects/LandBench/raw/<source>/`.

**Spec:** `docs/superpowers/specs/2026-12-10-landbench-design.md`
**Source survey:** `/burg/glab/users/pg2328/landbench_inv/sources_p4.md`

## Global Constraints
- No account creation, no forms, no credentials (user 2026-12-13; P4b covers account-gated sources).
- Every file gets a sidecar/manifest entry: source URL, version, retrieval UTC, size, sha256, git SHA.
- Reconstruction / gap-filled products are downloaded only if listed, and labelled `optional_eval`.
- Cluster: login node = edit + sbatch only. Network jobs via sbatch `--account=glab`.
- Votes (author/GLM/codex, unanimous 2026-12-13): ERA5 store mask lsm > 0 incl. ice sheets;
  ESA-CCI SM COMBINED v09.2 only; Caravan v1.6 + USGS NWIS daily 2015–2023 for the CAMELS-US
  gauges; SNOTEL all active+inactive stations, daily SWE + snow depth + precip, 2000–2023.
- Reviews: codex AND GLM on every task and every fix round.

## Review Focus
1. Interrupted job rerun → resumes, never re-downloads complete files, never keeps a truncated file.
2. Server returns HTML error page with HTTP 200 → detected (size/format check), not saved as data.
3. ERA5 hour missing in ARCO → fatal for that hour, logged, job continues other hours, final audit lists it.
4. SNOTEL values in inches → converted to mm with the conversion recorded; never mixed units.
5. NWIS gauge with provisional/estimated flags → flags kept alongside values (no silent drop/keep).

---

### Task 1: ERA5 hourly land-only store
**Files:** `scripts/data/landbench/download/era5_arco_land.py`, `scripts/cluster/landbench/era5_arco_land.sbatch`, test `tests/land/unit/landbench/test_era5_arco_land.py`
**Interfaces:** `land_index(lsm: np.ndarray) -> np.ndarray` (flat indices, lsm > 0); `extract_hour(ds, t, vars, idx) -> dict[str, np.ndarray]`; store `/burg/glab/projects/LandBench/raw/era5_land_hourly.zarr` dims `(time, cell)`, coords `lat, lon` per cell; vars `2m_temperature, 2m_dewpoint_temperature, surface_pressure, 10m_u_component_of_wind, 10m_v_component_of_wind, surface_solar_radiation_downwards, surface_thermal_radiation_downwards, total_precipitation` (ARCO names, verify), float32, 2000-01-01T00 → 2023-12-31T23.
- [ ] Tests: land_index on synthetic lsm; extract_hour on a tiny synthetic dataset; resume skips filled time blocks (completion bitmap in attrs); missing hour → recorded in `missing_hours`, not zero-filled.
- [ ] Implement (xarray open_zarr on ARCO, consolidated; process in monthly blocks; threads; write region=).
- [ ] Smoke: one day via sbatch, compare 3 cells against the ARCO values directly.
- [ ] Full run via sbatch (array by year allowed). Report size, wall time, missing hours.

### Task 2: Small open sources
**Files:** `scripts/data/landbench/download/{esacci_sm,caravan,nwis_camels,snotel,tropomi_sif_caltech}.py`, one sbatch, tests `tests/land/unit/landbench/test_download_open.py`
**Interfaces:** shared `fetch(url, dest, expect_bytes=None, sha256=None) -> Path` (atomic, resumable, HTML-error detection) — search repo first for an existing downloader and reuse it.
- [ ] ESA-CCI SM COMBINED v09.2 daily 2000–2023 (CEDA).
- [ ] Caravan v1.6 (Zenodo) — record DOI + file checksums from Zenodo API.
- [ ] USGS NWIS daily discharge 2015–2023 for CAMELS-US gauge ids (ids from Caravan camels attributes); keep qualifier codes.
- [ ] SNOTEL daily SWE, snow depth, precip, all stations, 2000–2023 (NRCS AWDB REST); inches → mm with `constants`-free exact factor 25.4 recorded.
- [ ] TROPOMI SIF ungridded (Köhler, CaltechDATA) 2018–2023.
- [ ] Each: test on mocked responses; real run via sbatch; manifest entries.
