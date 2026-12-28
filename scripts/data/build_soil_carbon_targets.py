"""Build 0-1 m soil organic carbon targets on the 2 deg land grid (GCB2026 assimilation).

Sources (user choice 2026-12-21): FAO HWSD v2.0 (30" SMU raster + ISRIC SQLite
layer table) and the ISRIC WoSIS 2023-December snapshot profiles.

Votes (Claude + GLM; codex unavailable, usage limit to 2026-12-22):
  V1a stock per component and layer = OC/100 * BULK * dz * (1 - COARSE/100), summed
      over D1-D5 (0-100 cm), then SHARE-weighted (product before averaging).
  V2a HWSD2 BULK kept for organic soils (measured: mean 0.35 g/cm3 where OC>12%).
  V3a water/glacier/no-data/urban units are invalid area; -7 layers (absent below
      shallow LP/CR soils) are zero stock (vote 2026-12-21: codex A, GLM A+B, Claude A);
      dune/shallow/salt
      groups use the existing WRB fills; missing deeper layers count as zero.
  V4a exact 30" -> 1 deg area-weighted blocks, then 1 deg pairs onto the model's
      2 deg cells (edges at odd degrees of longitude), weighted by valid soil area.
  V6a WoSIS: measured ORGC and fine-earth BD covering 0-100 cm, gaps <= 10 cm,
      missing coarse fragments = 0, any year, profiles averaged per 2 deg column.
  V7a sigma: HWSD 0.5*stock (floor 1 kgC/m2); WoSIS sqrt(sd^2/n + (0.5*mean)^2).
  V9a pixel area weighted by SMU soil share (1 - SHARE of water/glacier/urban);
      no-data and missing-OC components stay renormalised as unknown soil
      (vote 2026-12-21: Q1 apply 3-0; Q2 GLM+Claude water/glacier/urban only, codex also nodata).
  V8a HWSD cells with valid soil area < 50 % of model land area are excluded.
``hwsd_mineral_*`` is the same without peat and permafrost soils (WRB groups HS and CR), whose carbon the
model's soil pools do not describe (codex + GLM + Claude, 2026-12-28).
Output: one npz on the model grid (lat -89..89 ascending, lon 0..358).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.land.surface_data.aggregate import aggregate_raster_streaming
from legoesm.land.surface_data.raster import open_bil_memmap
from legoesm.land.surface_data.sources.hwsd2 import HWSD2_LAYER_DZ, WRB_TEXTURE_FILL

TOP_LAYERS = ("D1", "D2", "D3", "D4", "D5")      # 0-100 cm
INVALID_CODES = (-1, -2, -6, -9)                 # water, glacier, no data, urban/technic
NON_SOIL_CODES = (-1, -2, -9)                    # water, glacier, urban: no soil area
PEAT_AND_PERMAFROST = ("HS", "CR")                # Histosols, Cryosols
ABSENT_LAYER_CODE = -7                          # layer below a shallow soil (rock/permafrost)
REL_SIGMA = 0.5
SIGMA_FLOOR = 1.0                                # kgC/m2
MIN_VALID_FRAC = 0.5
MAX_GAP_CM = 10.0
BD_PRIORITY = ("bdfiod", "bdfi33", "bdfifm", "bdfiad")   # fine-earth bulk density


def hwsd_smu_stock(df) -> np.ndarray:
    """0-1 m SOC stock [kgC/m2] per SMU id (NaN = invalid). ``df`` = HWSD2_LAYERS rows."""
    d = df[df["LAYER"].isin(TOP_LAYERS)].copy()
    props = d[["ORG_CARBON", "BULK", "COARSE"]].astype(float)
    # -7 = no soil at this depth (below shallow LP / CR profiles): zero stock, not fill/invalid.
    absent = (props == ABSENT_LAYER_CODE).any(axis=1)
    if (absent & (d["LAYER"] == "D1")).any():
        raise ValueError("HWSD2 absent-layer code -7 in D1")
    if (absent & (props["ORG_CARBON"] > 0)).any():
        raise ValueError("HWSD2 row has measured ORG_CARBON alongside absent-layer code -7")
    props.loc[absent] = 0.0
    code = props.where(props < 0).min(axis=1)                   # special-unit code
    for grp, fill in WRB_TEXTURE_FILL.items():
        sel = code.notna() & (d["WRB2"] == grp)
        props.loc[sel, "ORG_CARBON"] = fill["ORG_CARBON"]
        props.loc[sel, "BULK"] = fill["BULK"]
        props.loc[sel, "COARSE"] = 0.0
    invalid = code.isin(INVALID_CODES) | (code.notna() & ~d["WRB2"].isin(list(WRB_TEXTURE_FILL)))
    dz = d["LAYER"].map(dict(zip(TOP_LAYERS, HWSD2_LAYER_DZ[:5]))).to_numpy()
    layer = (props["ORG_CARBON"] / 100.0 * props["BULK"] * 1000.0 * dz
             * (1.0 - props["COARSE"].fillna(0.0) / 100.0))
    d["stock"] = layer.fillna(0.0).where(~invalid, np.nan)     # missing deep layer -> 0
    d["d1_ok"] = (d["LAYER"] == "D1") & d["stock"].notna() & props["ORG_CARBON"].notna()
    comp = d.groupby(["HWSD2_SMU_ID", "SEQUENCE"]).agg(
        stock=("stock", lambda s: s.sum(min_count=len(s))), share=("SHARE", "first"),
        ok=("d1_ok", "any"))
    comp = comp[comp["ok"] & comp["stock"].notna()]
    w = comp["share"] * comp["stock"]
    smu = (w.groupby(level=0).sum() / comp["share"].groupby(level=0).sum())
    out = np.full(int(df["HWSD2_SMU_ID"].max()) + 1, np.nan)
    out[smu.index.to_numpy(dtype=np.int64)] = smu.to_numpy()
    return out


def hwsd_smu_soil_share(df) -> np.ndarray:
    """Soil fraction of each SMU's area: 1 - SHARE of water/glacier/urban components (V9a)."""
    d1 = df[df["LAYER"] == "D1"]
    code = d1[["ORG_CARBON", "BULK", "COARSE"]].astype(float).where(lambda x: x < 0).min(axis=1)
    total = d1.groupby("HWSD2_SMU_ID")["SHARE"].sum()
    nonsoil = d1[code.isin(NON_SOIL_CODES)].groupby("HWSD2_SMU_ID")["SHARE"].sum()
    out = np.ones(int(df["HWSD2_SMU_ID"].max()) + 1)
    out[total.index.to_numpy(dtype=np.int64)] = (
        1.0 - nonsoil.reindex(total.index, fill_value=0.0) / total).clip(0.0, 1.0).to_numpy()
    return out


def component_share(df, soils) -> np.ndarray:
    """Share of each SMU's soil (water, glacier and urban left out) that belongs to the components in ``soils``."""
    def soil(rows):
        d1 = rows[rows["LAYER"] == "D1"]
        code = d1[["ORG_CARBON", "BULK", "COARSE"]].astype(float).where(lambda x: x < 0).min(axis=1)
        return d1[~code.isin(NON_SOIL_CODES)].groupby("HWSD2_SMU_ID")["SHARE"].sum()
    whole = soil(df)
    out = np.zeros(int(df["HWSD2_SMU_ID"].max()) + 1)
    out[whole.index.to_numpy(dtype=np.int64)] = (soil(soils).reindex(whole.index, fill_value=0.0) / whole).to_numpy()
    return out


def soil_weighted_onedeg(mean_layers, frac_any):
    """1 deg (stock per soil area, soil area frac) from block means of [stock*share, share]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean1 = np.where(mean_layers[..., 1] > 0, mean_layers[..., 0] / mean_layers[..., 1], np.nan)
    return mean1, np.nan_to_num(frac_any * mean_layers[..., 1])


def cell_area_m2(lat_edges_deg: np.ndarray, dlon_deg: float) -> np.ndarray:
    s = np.sin(np.deg2rad(lat_edges_deg))
    return constants.R_earth ** 2 * np.deg2rad(dlon_deg) * np.abs(np.diff(s))


def onedeg_to_model(mean1, frac1, lat1, lon1, nlat=90, nlon=180):
    """Combine 1 deg (mean over valid soil, valid frac) onto 2 deg cells centred on lon 0,2,..."""
    a1 = cell_area_m2(np.r_[lat1 + 0.5, lat1[-1] - 0.5], 1.0)          # per 1 deg row
    va = frac1 * a1[:, None]                                          # valid soil area
    iy = np.floor((lat1 + 90.0) / 2.0).astype(int)
    ix = np.floor(((lon1 + 1.0) % 360.0) / 2.0).astype(int)
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    num = np.zeros((nlat, nlon)); den = np.zeros((nlat, nlon))
    np.add.at(num, (IY, IX), np.nan_to_num(mean1) * va)
    np.add.at(den, (IY, IX), va)
    lat2 = -89.0 + 2.0 * np.arange(nlat)
    a2 = cell_area_m2(np.r_[lat2 - 1.0, lat2[-1] + 1.0], 2.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        stock = np.where(den > 0, num / den, np.nan)
    return stock, den / a2[:, None], a2


def wosis_profile_stock(lay) -> "object":
    """Per-profile 0-100 cm stock [kgC/m2] from merged layer rows (orgc, bd, cfvo, depths)."""
    import pandas as pd
    l = lay.dropna(subset=["orgc", "bd"]).copy()
    l["top"] = l["upper_depth"].clip(0, 100); l["bot"] = l["lower_depth"].clip(0, 100)
    l = l[l["bot"] > l["top"]]
    l["s"] = (l["orgc"] / 1000.0 * l["bd"] * 1000.0 * (l["bot"] - l["top"]) / 100.0
              * (1.0 - l["cfvo"].fillna(0.0) / 100.0))
    rows = []
    for pid, g in l.sort_values(["profile_id", "top"]).groupby("profile_id"):
        edges = np.r_[0.0, g["bot"].cummax().to_numpy()[:-1]]
        gaps = np.r_[g["top"].to_numpy() - edges, 100.0 - g["bot"].max()]
        cover = (g["bot"] - g["top"]).sum()
        if gaps.max() > MAX_GAP_CM or gaps.min() < -1e-6:                 # gap or overlap
            continue
        rows.append((pid, g["s"].sum() * 100.0 / cover))                  # gaps scaled
    return pd.DataFrame(rows, columns=["profile_id", "stock"]).set_index("profile_id")


def wosis_columns(prof, nlat=90, nlon=180):
    iy = np.floor((prof["latitude"].to_numpy() + 90.0) / 2.0).astype(int).clip(0, nlat - 1)
    ix = np.floor(((prof["longitude"].to_numpy() + 1.0) % 360.0) / 2.0).astype(int)
    key = iy * nlon + ix
    s = prof["stock"].to_numpy()
    n = np.bincount(key, minlength=nlat * nlon)
    m = np.bincount(key, weights=s, minlength=nlat * nlon) / np.maximum(n, 1)
    v = np.bincount(key, weights=s ** 2, minlength=nlat * nlon) / np.maximum(n, 1) - m ** 2
    sd = np.sqrt(np.maximum(v, 0.0))
    sig = np.sqrt(sd ** 2 / np.maximum(n, 1) + (REL_SIGMA * m) ** 2)
    shape = (nlat, nlon)
    return (np.where(n > 0, m, np.nan).reshape(shape), np.where(n > 0, sig, np.nan).reshape(shape),
            n.reshape(shape))


def load_wosis(d):
    import pandas as pd
    lay = pd.read_csv(f"{d}/wosis_202312_layers.tsv", sep="\t",
                      usecols=["profile_id", "layer_id", "upper_depth", "lower_depth"])
    def val(name):
        t = pd.read_csv(f"{d}/wosis_202312_{name}.tsv", sep="\t", usecols=["layer_id", "value_avg"])
        return t.groupby("layer_id")["value_avg"].mean()
    lay["orgc"] = lay["layer_id"].map(val("orgc"))
    bd = None
    for name in BD_PRIORITY:
        b = lay["layer_id"].map(val(name))
        bd = b if bd is None else bd.fillna(b)
    lay["bd"] = bd
    lay["cfvo"] = lay["layer_id"].map(val("cfvo"))
    prof = wosis_profile_stock(lay)
    pr = pd.read_csv(f"{d}/wosis_202312_profiles.tsv", sep="\t",
                     usecols=["profile_id", "latitude", "longitude"]).set_index("profile_id")
    return prof.join(pr, how="inner").dropna()


def main(argv=None):
    import pandas as pd
    import netCDF4
    ap = argparse.ArgumentParser()
    ap.add_argument("--hwsd-dir", required=True)
    ap.add_argument("--wosis-dir", required=True)
    ap.add_argument("--land-tape", required=True, help="model tape with land_fraction")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise FileExistsError(a.out)

    with sqlite3.connect(f"file:{a.hwsd_dir}/HWSD2.sqlite?mode=ro", uri=True) as c:
        df = pd.read_sql("select HWSD2_SMU_ID, SEQUENCE, SHARE, LAYER, ORG_CARBON, BULK, COARSE, WRB2 "
                         "from HWSD2_LAYERS", c)
    mm, hdr = open_bil_memmap(f"{a.hwsd_dir}/HWSD2.bil")

    def on_model_grid(soils):
        lut = hwsd_smu_stock(soils)
        share = hwsd_smu_soil_share(df) * component_share(df, soils)
        def transform(block, _lat):
            smu = block.astype(np.int64)
            ok = (smu != hdr.nodata) & (smu < lut.size)
            i = np.where(ok, smu, 0)
            v, s = lut[i], share[i]
            return np.stack([np.nan_to_num(v) * s, s], axis=-1), ok & np.isfinite(v)
        mean_layers, frac_any, lat1, lon1 = aggregate_raster_streaming(mm, hdr, 1.0, transform,
                                                                       coarse_rows_per_chunk=4)
        return onedeg_to_model(*soil_weighted_onedeg(mean_layers, frac_any), lat1, lon1)

    stock, vfrac, a2 = on_model_grid(df)
    mineral, mineral_frac, _ = on_model_grid(df[~df["WRB2"].isin(PEAT_AND_PERMAFROST)])

    with netCDF4.Dataset(a.land_tape) as ds:
        lf = np.asarray(ds["land_fraction"][:], dtype=float)
        lf = lf[0] if lf.ndim == 3 else lf
    keep = (lf > 0) & np.isfinite(stock) & (vfrac >= MIN_VALID_FRAC * lf)
    keep_mineral = (lf > 0) & np.isfinite(mineral) & (mineral_frac >= MIN_VALID_FRAC * lf)
    sigma = np.maximum(REL_SIGMA * stock, SIGMA_FLOOR)

    prof = load_wosis(a.wosis_dir)
    wm, ws, wn = wosis_columns(prof)
    wkeep = (lf > 0) & (wn > 0)

    total = float(np.nansum(stock * vfrac * a2[:, None]) / 1e12)     # kg -> PgC
    total_kept = float(np.nansum(np.where(keep, stock * lf * a2[:, None], 0.0)) / 1e12)
    np.savez(a.out, lat=-89.0 + 2.0 * np.arange(90), lon=2.0 * np.arange(180),
             hwsd_stock=np.where(keep, stock, np.nan), hwsd_sigma=np.where(keep, sigma, np.nan),
             hwsd_valid_frac=vfrac, land_fraction=lf,
             hwsd_mineral_stock=np.where(keep_mineral, mineral, np.nan), hwsd_mineral_frac=mineral_frac,
             hwsd_mineral_sigma=np.where(keep_mineral, np.maximum(REL_SIGMA * mineral, SIGMA_FLOOR), np.nan),
             wosis_stock=np.where(wkeep, wm, np.nan), wosis_sigma=np.where(wkeep, ws, np.nan),
             wosis_n=np.where(wkeep, wn, 0), wosis_lat=prof["latitude"].to_numpy(),
             wosis_lon=prof["longitude"].to_numpy(), wosis_profile_stock=prof["stock"].to_numpy())
    summary = dict(hwsd_total_PgC=total, hwsd_target_total_PgC=total_kept,
                   hwsd_target_columns=int(keep.sum()), land_columns=int((lf > 0).sum()),
                   hwsd_mineral_total_PgC=float(np.nansum(mineral * mineral_frac * a2[:, None]) / 1e12),
                   hwsd_mineral_target_columns=int(keep_mineral.sum()),
                   wosis_profiles=int(len(prof)), wosis_columns=int(wkeep.sum()))
    print(json.dumps(summary))
    with open(a.out.replace(".npz", ".json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
