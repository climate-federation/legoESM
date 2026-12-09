"""Colour maps and colour-bar limits of the comparison figures of the AMIP validation, stratosphere and CMIP6
multi-model ("mmm") suites, in one table.  UNREVIEWED.

Rules (AGU 2026 figure clean-up):
  R1  data panels of one figure (legoESM and its reference, every row) share one colour map and one set of limits;
  R2  difference panels use a different colour family from the data panels: RdBu_r for temperature-, wind-,
      pressure- and radiation-like fields, BrBG for water fields; data panels are sequential (plasma for
      temperature, YlGnBu for water) or, for signed data, PuOr_r;
  R3  all difference panels of one figure share one symmetric limit (a round number covering the 99th percentile
      of |difference| of the 1979-1983 mean);
  R4  zonal-wind figures: the difference panels use the data panels' limits;
  R5  the limits are fixed per figure (taken from the 1979-1983 mean, rounded), not from the run's own data, so
      runs can be compared by eye.
Only colours and limits are set here; nothing that is computed or written as a number depends on this table.

Set FIGURE_SCALES_STATS=<file> to append, per plotted figure, the data range and |difference| percentiles of the
panels actually drawn (JSON lines); that is how the table values were measured.
"""
from __future__ import annotations

import json
import os
from collections import namedtuple

import numpy as np

SEQ_T, SEQ_W, DIV, BIAS, BIAS_W = "plasma", "YlGnBu", "PuOr_r", "RdBu_r", "BrBG"

# figure key -> (data colour map, data low, data high, difference colour map, difference limit).
# Values: 1979-1983 mean (legoESM 60-month mean annual cycle against ERA5 1979-1983 / GPCP / CERES climatologies, and
# against the CMIP6 1979-1983 mean for the mmm_ keys; storm tracks from 1983): data limits = round numbers around the
# 1st-99th percentile of all data panels (symmetric for PuOr_r), difference limit = round number >= the 99th
# percentile of |difference| (measured 1 Dec 2026, colorfix_1201/measure).  Exceptions, kept at their earlier fixed
# values because the figure is drawn for the stratosphere and the troposphere would set the scale: the psi* panels
# (strat_psi_star, bdc_psi_star, mmm_bdc_psi_star) and the stratospheric water vapour (strat_h2o).
# Sea-level pressure and 500 hPa height: the difference limit covers the 99th percentile over points whose surface is
# below 1500 m (sea-level reduction over high terrain would set it otherwise); larger values saturate (extended bar).
# data low/high None = the figure has no data panels drawn from this entry; limit None = no difference panel.
Scale = namedtuple("Scale", "cmap lo hi bcmap blim")
SCALES = {
    # ---- maps, validation suite (reference: observations / ERA5)
    "seasonal_pr": Scale(SEQ_W, 0.0, 12.0, BIAS_W, 8.0),
    "seasonal_swcre": Scale("Blues_r", -140.0, 0.0, BIAS, 60.0),
    "seasonal_lwcre": Scale("viridis", 0.0, 70.0, BIAS, 40.0),
    "seasonal_tas_land": Scale(SEQ_T, 210.0, 310.0, BIAS, 8.0),
    "seasonal_psl": Scale("viridis", 975.0, 1040.0, BIAS, 25.0),   # difference limit: terrain below 1500 m
    "seasonal_zg500": Scale("viridis", 4800.0, 5900.0, BIAS, 200.0),  # difference limit: terrain below 1500 m
    "storm_tracks": Scale("magma_r", 0.0, 50.0, BIAS, 25.0),
    # ---- pressure-latitude sections, validation suite
    "section_ua": Scale(DIV, -60.0, 60.0, BIAS, 60.0),          # R4
    "section_ta": Scale(SEQ_T, 190.0, 300.0, BIAS, 15.0),
    "section_hus": Scale(SEQ_W, 0.0, 16.0, BIAS_W, 0.8),
    "section_hur": Scale(SEQ_W, 0.0, 100.0, BIAS_W, 40.0),
    "section_psi": Scale(DIV, -25.0, 25.0, BIAS, 8.0),
    # ---- latitude x month, validation suite (hovmoller_zonal)
    "latmonth_pr": Scale(SEQ_W, 0.0, 8.0, BIAS_W, 3.0),
    "latmonth_ua200": Scale(DIV, -50.0, 50.0, BIAS, 50.0),      # R4
    # ---- CMIP6 multi-model mean ("mmm"): maps (reference: the CMIP6 mean)
    "mmm_map_rsut": Scale("viridis", 0.0, 350.0, BIAS, 50.0),
    "mmm_map_rlut": Scale("inferno", 120.0, 300.0, BIAS, 40.0),
    "mmm_map_net_toa": Scale(DIV, -200.0, 200.0, BIAS, 40.0),
    "mmm_map_swcre": Scale("Blues_r", -140.0, 0.0, BIAS, 50.0),
    "mmm_map_lwcre": Scale("viridis", 0.0, 70.0, BIAS, 30.0),
    "mmm_map_clt": Scale("Blues", 0.0, 100.0, BIAS_W, 30.0),
    "mmm_map_clwvi": Scale("Blues", 0.0, 0.2, BIAS_W, 0.15),
    "mmm_map_clivi": Scale("Blues", 0.0, 0.08, BIAS_W, 0.08),
    "mmm_map_tas": Scale(SEQ_T, 210.0, 310.0, BIAS, 6.0),
    "mmm_map_prw": Scale(SEQ_W, 0.0, 60.0, BIAS_W, 10.0),
    "mmm_map_pr": Scale(SEQ_W, 0.0, 12.0, BIAS_W, 6.0),
    "mmm_map_evspsbl": Scale(SEQ_W, 0.0, 8.0, BIAS_W, 2.5),
    "mmm_map_psl": Scale("viridis", 975.0, 1040.0, BIAS, 25.0),   # difference limit: terrain below 1500 m
    "mmm_map_hfls": Scale("YlOrRd", 0.0, 250.0, BIAS, 80.0),
    "mmm_map_hfss": Scale(DIV, -100.0, 100.0, BIAS, 40.0),
    "mmm_map_rsds": Scale("YlOrRd", 0.0, 400.0, BIAS, 60.0),
    "mmm_map_rlds": Scale("inferno", 50.0, 450.0, BIAS, 40.0),
    "mmm_map_zg500": Scale("viridis", 4800.0, 5900.0, BIAS, 200.0),  # difference limit: terrain below 1500 m
    "mmm_storm_tracks": Scale("magma_r", 0.0, 50.0, BIAS, 10.0),
    # ---- mmm sections and latitude x month
    "mmm_section_ua": Scale(DIV, -60.0, 60.0, BIAS, 60.0),      # R4
    "mmm_section_ta": Scale(SEQ_T, 190.0, 300.0, BIAS, 8.0),
    "mmm_section_hus": Scale(SEQ_W, 0.0, 16.0, BIAS_W, 0.8),
    "mmm_section_hur": Scale(SEQ_W, 0.0, 100.0, BIAS_W, 30.0),
    "mmm_section_psi": Scale(DIV, -25.0, 25.0, BIAS, 8.0),
    "mmm_latmonth_pr": Scale(SEQ_W, 0.0, 8.0, BIAS_W, 2.0),
    "mmm_latmonth_ua200": Scale(DIV, -50.0, 50.0, BIAS, 50.0),  # R4
    # ---- stratosphere (stratosphere suite: vs ERA5; mmm_strat: vs the CMIP6 mean)
    "strat_overview_T": Scale(SEQ_T, 180.0, 300.0, BIAS, 20.0),
    "strat_overview_u": Scale(DIV, -80.0, 80.0, BIAS, 80.0),    # R4
    "strat_psi_star": Scale(DIV, -10.0, 10.0, None, None),
    "mmm_strat_overview_T": Scale(SEQ_T, 180.0, 300.0, BIAS, 8.0),
    "mmm_strat_overview_u": Scale(DIV, -60.0, 60.0, BIAS, 60.0),  # R4
    "mmm_bdc_psi_star": Scale(DIV, -10.0, 10.0, BIAS, 4.0),
    "utls_T": Scale(SEQ_T, 180.0, 260.0, BIAS, 15.0),
    "utls_u": Scale(DIV, -50.0, 50.0, BIAS, 50.0),              # R4
    "utls_N2": Scale("viridis", 0.0, 8.0, BIAS, 2.0),
    "mmm_utls_T": Scale(SEQ_T, 180.0, 260.0, BIAS, 8.0),
    "mmm_utls_u": Scale(DIV, -50.0, 50.0, BIAS, 50.0),          # R4
    "mmm_utls_N2": Scale("viridis", 0.0, 8.0, BIAS, 1.5),
    "eddy_vT": Scale(DIV, -25.0, 25.0, BIAS, 10.0),
    "eddy_uv": Scale(DIV, -80.0, 80.0, BIAS, 40.0),
    "eddy_cl": Scale("Blues", 0.0, 30.0, BIAS_W, 25.0),
    "eddy_qc": Scale("Blues", 0.0, 35.0, BIAS_W, 15.0),
    "eddy_qi": Scale("Blues", 0.0, 10.0, BIAS_W, 4.0),
    "composition_T": Scale(SEQ_T, 190.0, 300.0, BIAS, 15.0),
    "composition_H2O": Scale(SEQ_W, 1.0, 30000.0, BIAS_W, 200.0),   # log levels; difference in percent
    "composition_O3": Scale("viridis", 0.02, 10.0, BIAS, 40.0),    # log levels; difference in percent
    "strat_h2o": Scale(SEQ_W, 0.0, 12.0, BIAS_W, 4.0),
    "bdc_psi_star": Scale(DIV, -12.0, 12.0, BIAS, 3.0),            # nonlinear levels kept in the stratosphere suite
}


def get(key):
    """The Scale of one figure; an unknown key is an error (no silent default)."""
    if key not in SCALES:
        raise KeyError(f"figure_scales: no colour scale for {key!r}")
    return SCALES[key]


def _nice_levels(lo, hi, nmax, even=False):
    """Levels from lo to hi (both included) with a round step (1, 2, 2.5 or 5 times a power of ten) and at most nmax
    intervals; even=True keeps an even number of intervals so that 0 is a level of a symmetric range."""
    import math
    for n in range(nmax, 3, -1):
        if even and n % 2:
            continue
        st = (hi - lo) / n
        m = st / 10 ** math.floor(math.log10(st))
        if any(abs(m - x) < 1e-9 for x in (1, 2, 2.5, 5, 10)):
            return np.linspace(lo, hi, n + 1)
    return np.linspace(lo, hi, nmax + 1)


def data_levels(key, n=25):
    """Contour levels of the data panels, lo to hi with a round step."""
    s = get(key)
    return _nice_levels(s.lo, s.hi, n, even=s.cmap == DIV)


def log_levels(key, n=16):
    s = get(key)
    return np.geomspace(s.lo, s.hi, n)


def bias_levels(key, n=25):
    """Symmetric contour levels of the difference panels, -blim .. +blim, 0 a level."""
    lim = get(key).blim
    return _nice_levels(-lim, lim, n, even=True)


def record(key, data=(), bias=(), low=None):
    """Append the plotted panels' range to $FIGURE_SCALES_STATS (no-op when unset).  low: optional boolean mask
    (lat, lon) of points whose surface is below 1500 m; the |difference| percentile over those points is added."""
    path = os.environ.get("FIGURE_SCALES_STATS")
    if not path:
        return
    def cat(xs):
        xs = [np.ravel(np.asarray(x, float)) for x in xs if x is not None]
        xs = np.concatenate(xs) if xs else np.array([])
        return xs[np.isfinite(xs)]
    d, b = cat(data), cat(bias)
    rec = {"key": key}
    if d.size:
        rec.update(data_p1=float(np.percentile(d, 1)), data_p2=float(np.percentile(d, 2)), data_p98=float(np.percentile(d, 98)),
                   data_p99=float(np.percentile(d, 99)), data_min=float(d.min()), data_max=float(d.max()))
    if b.size:
        rec.update(absdiff_p99=float(np.percentile(np.abs(b), 99)), absdiff_max=float(np.abs(b).max()))
    if low is not None:
        bl = [np.asarray(x, float)[..., low] for x in bias if x is not None]
        bl = np.concatenate([x[np.isfinite(x)] for x in bl]) if bl else np.array([])
        if bl.size:
            rec.update(absdiff_p99_below1500m=float(np.percentile(np.abs(bl), 99)))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def bars(fig, groups, each=True, **kw):
    """Colour bars: groups = [(mappable, axes list, label or None), ...].  each=False: one bar per group, attached to
    the whole group (only for figures whose subplot positions are not adjusted afterwards: fig.subplots_adjust would
    move the panels away from the bar); each=True: the same bar beside every panel of the group."""
    for m, axes, label in groups:
        axes = [a for a in np.ravel(axes) if a is not None and a.axison]
        if m is None or not axes:
            continue
        if each:                      # no label beside every panel: it would run into the next panel's axis
            for a in axes:
                fig.colorbar(m, ax=a, **kw)
        else:
            fig.colorbar(m, ax=axes, label=label, **kw)
