"""Offline EC-site (eddy-covariance flux tower) evaluation of the two-leaf canopy.

Runs the prognostic multilayer land model with the two-leaf canopy surface scheme
at a single FLUXNET site and writes one NetCDF with the modelled and observed
fluxes that ``scripts/plot/plot_ec_site_combined.py`` reads:

    modelled : gpp_mod, le_mod (+ le_canopy/le_soil partition), h_mod, ustar_mod,
               theta_prof (soil-moisture profile)
    observed : gpp_obs, le_obs, h_obs, ustar_obs, swc_obs, plus the energy-balance
               closure-corrected le_obs_corr / h_obs_corr (band edge in the figures)
    a ``valid`` mask (all-inputs-observed steps), a ``reverted`` mask (steps the
    NaN guard rolled back, or the land step HELD because its unsolved canopy's
    fallback was rejected, so a model failure is distinguishable from missing
    observations), and the site attrs.

Per-site physics (tower height, rooting/column depth) come from the consolidated
``EC_SITE_PHYSICS`` table in ``run_ec_site.py``; soil hydraulics come from the
per-site texture table. Both are the reproducible defaults — no hand-set
environment is needed.

Usage
-----
    python scripts/run/run_ec_site_evaluation.py --site DE-Hai --out DE-Hai.nc \
        --driver-dir /path/to/sitelevel/nc --year-lo 2010 --year-hi 2013

The driver NetCDF is the DifferBESS ``<SITE>_driver_v2[_gapfree|_etcorr].nc``
half-hourly forcing (SW/LW down, T, q, wind, precip, CO2, plus per-step LAI /
Vcmax and the observed fluxes). See docs/land/ec_site_evaluation_runbook.md.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import jax
import jax.numpy as jnp
import pandas as pd
import xarray as xr

from legoesm import constants
from legoesm.land.boundary_data.ec_site import read_ec_site_driver
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.land.canopy.config import VALID_SW_SCHEMES
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, step_multilayer_land_with_diagnostics)
from legoesm.thermo import latent_heat_vaporization

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from run_ec_site import (  # noqa: E402
    _build_land_config, _texture_lookup, _DEFAULT_TEXTURE_CSV, ec_site_physics,
    _scale_two_leaf_params, _site_mean_vcmax25, _clmml_land_params, _CLMML_SAI,
    clm_pft_for_site, _any_nonfinite, _is_array_leaf)
from legoesm.land.canopy.config import CLMMLCanopyConfig  # noqa: E402

CANOPY_SCHEMES = ("two_leaf", "clmml")

_GC_PER_UMOL_CO2 = 12.0e-6   # gC per umol CO2 (canopy GPP is gC/m2/s; obs is umol)
# Physical-plausibility bounds for the FLUXNET closure-corrected observations, used
# to reject fill sentinels (e.g. -9999) and gross outliers before they can leak into
# the closure-uncertainty band.  Generous FLUXNET daily-flux ranges, not tunables.
_ET_RANGE_MM_DAY = (-50.0, 100.0)     # daily evapotranspiration [mm/day]
_H_RANGE_W_M2 = (-1000.0, 1500.0)     # sensible heat flux [W/m2]


def _find_driver(driver_dir: str, site: str) -> str:
    """Prefer the pre-gapfilled driver; fall back to etcorr / base v2 (the reader
    gap-fills internally for sites without a ``*_gapfree.nc``)."""
    for suffix in ("_driver_v2_gapfree.nc", "_driver_v2_etcorr.nc", "_driver_v2.nc"):
        p = os.path.join(driver_dir, site + suffix)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"no {site}_driver_v2[_gapfree|_etcorr].nc in {driver_dir!r}")


# Big-leaf site inputs handed to CLM-ML as the SAME physical quantity (user
# decision 2026-12-10; voted a/a/a): foliage clumping index and leaf optics.
_CLMML_SITE_FIELDS = ("CI", "leaf_rho_vis", "leaf_tau_vis", "leaf_rho_nir", "leaf_tau_nir")


def _clmml_site_tables(cp, sl) -> dict:
    """Window means of the big-leaf clumping index and leaf optics for CLM-ML."""
    out = {}
    for k in _CLMML_SITE_FIELDS:
        a = getattr(cp, k, None)
        a = np.asarray(a, dtype=float).ravel()[sl] if a is not None else np.array([])
        a = a[np.isfinite(a)]
        if not a.size:
            raise ValueError(f"no finite big-leaf {k} in the window for CLM-ML")
        out[k] = float(a.mean())
    return out


def _install_clmml_site_tables(pft: int, slope_scale: float, tables: dict | None) -> None:
    """Install CLM-ML's per-PFT tables for ``pft``: Ball-Berry slope x
    ``slope_scale`` and, when ``tables`` is given, the site clumping index and
    leaf optics (``None`` = the stock tables).

    The backend modules hold BY-VALUE copies of ``MLpftcon`` / ``pftcon``, so each
    consumer's copy is replaced; tables are rebuilt from a fresh ``Init`` so calls
    never compound.  ``CanopyNitrogenProfile`` is jitted and bakes the clumping
    in at trace time, so its cache is cleared.  Process-global: one table set at a
    time.
    """
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import (
        MLLeafPhotosynthesisMod as _photo, MLSolarRadiationMod as _rad,
        MLCanopyNitrogenProfileMod as _nit, MLpftconMod as _pftmod)
    from legoesm.land.canopy.clm_ml_backend.clm_src_main import (
        pftconMod as _pcmod, clm_varpar as _vp)
    ml = _pftmod.Init()
    ml = ml._replace(g1_BB=ml.g1_BB.at[pft].set(ml.g1_BB[pft] * slope_scale))
    pc = _pcmod.Init()
    if tables is not None:
        ml = ml._replace(clump_fac=ml.clump_fac.at[pft].set(tables["CI"]))
        pc = pc._replace(
            rhol=pc.rhol.at[pft, _vp.ivis].set(tables["leaf_rho_vis"])
                        .at[pft, _vp.inir].set(tables["leaf_rho_nir"]),
            taul=pc.taul.at[pft, _vp.ivis].set(tables["leaf_tau_vis"])
                        .at[pft, _vp.inir].set(tables["leaf_tau_nir"]))
    _photo.MLpftcon = _rad.MLpftcon = _nit.MLpftcon = ml
    _rad.pftcon = pc
    _nit.CanopyNitrogenProfile.clear_cache()


def run_evaluation(site: str, out_path: str, driver_dir: str,
                   year_lo: int = 0, year_hi: int = 9999,
                   stress_b0: bool = False, sw_scheme: str = "ryu",
                   canopy: str = "two_leaf", vcmax_scale: float = 1.0,
                   slope_scale: float = 1.0, **window) -> str:
    """Run the site and write the evaluation NetCDF; returns the output path.

    Thin wrapper: :func:`prepare_site` (driver, configs, initial state, step,
    observations) -> :func:`simulate` -> :func:`write_output`.  The calibration
    driver reuses the first two so it differentiates exactly this forward.
    """
    ctx = prepare_site(site, driver_dir, year_lo, year_hi, stress_b0=stress_b0,
                       sw_scheme=sw_scheme, canopy=canopy, vcmax_scale=vcmax_scale,
                       slope_scale=slope_scale, **window)
    return write_output(ctx, simulate(ctx), out_path)


def prepare_site(site: str, driver_dir: str, year_lo: int = 0, year_hi: int = 9999,
                 stress_b0: bool = False, sw_scheme: str = "ryu",
                 canopy: str = "two_leaf", vcmax_scale: float = 1.0,
                 slope_scale: float = 1.0, start: str | None = None,
                 ndays: int = 0, spinup_days: int = 0,
                 site_tables: bool = True,
                 soil_spinup_days: int | None = None) -> dict:
    """Everything one site run needs, as a dict (see :func:`run_evaluation`).

    ``canopy`` selects the surface scheme: ``two_leaf`` (big-leaf sunlit/shaded,
    jit ``lax.scan``) or ``clmml`` (CLM-ML multilayer, run EAGERLY one step at a
    time because its interface reads the per-step canopy structure on the host).
    The CLM-ML canopy gets the same site inputs ``run_ec_site.py`` gives it: PFT
    from the site IGBP + climate, the window-mean driver Vcmax25, Ball-Berry
    stomata, stem area ``_CLMML_SAI``.  Soil, rooting, tower height, forcing, NaN
    guard and output schema are shared by both schemes.

    ``vcmax_scale`` / ``slope_scale`` multiply the photosynthetic capacity
    (Vcmax25) and the Ball-Berry stomatal slope of the chosen scheme (two-leaf:
    the driver's C3 and C4 values; CLM-ML: the site Vcmax25 override and the
    site PFT's ``g1_BB``).  1.0 is a no-op; used by the per-site calibration.

    ``start`` (a date) selects a short window instead of ``year_lo..year_hi``:
    ``ndays`` scored days from the first step at/after ``start``, preceded by
    ``spinup_days`` unscored days (the run starts there, soil from the observed
    SWC).  ``ctx["score"]`` marks the scored steps.  With ``site_tables`` CLM-ML
    gets the big-leaf clumping index and leaf optics (window means over the
    scored days); ``False`` keeps CLM-ML's stock tables (before/after check).

    A window run starts from a spun-up soil (:func:`_spun_up_soil`, the same for
    both schemes): ``soil_spinup_days`` (None = ``_SOIL_SPINUP_DAYS``) of the
    default big-leaf lane, ending where the run starts; 0 = the whole column at
    the first observed (shallowest-sensor) SWC.
    """
    if canopy not in CANOPY_SCHEMES:
        raise ValueError(f"canopy {canopy!r} not supported {CANOPY_SCHEMES}")
    nc = _find_driver(driver_dir, site)
    t = pd.DatetimeIndex(xr.open_dataset(nc)["time"].values)
    # The prognostic scan advances the soil state one fixed dt per row, so the
    # driver time axis must be strictly increasing; a non-monotonic axis would both
    # break the contiguous-slice year filter below and desynchronise the soil state
    # from real time.  Validate the axis itself (before the heavy reader), not just
    # the filtered positions.
    if not np.all(np.diff(t.values.astype("i8")) > 0):
        raise ValueError(f"{site}: driver time axis is not strictly increasing")
    d = read_ec_site_driver(nc)
    if start is not None:
        spd = int(round(86400.0 / float(d.dt_s)))
        if spd * float(d.dt_s) != 86400.0:
            raise ValueError(f"{site}: dt {d.dt_s} s does not divide a day")
        i0 = int(np.searchsorted(t.values, np.datetime64(start)))
        lo, hi = i0 - spinup_days * spd, i0 + ndays * spd
        if ndays <= 0 or spinup_days < 0 or lo < 0 or hi > len(t):
            raise ValueError(f"{site}: window {start} -{spinup_days}/+{ndays} d "
                             f"is not inside the driver ({t[0]} .. {t[-1]})")
        # daily means reshape the window into rows of spd steps: the cadence must
        # be uniform and every scored day must start on its calendar date
        step = np.diff(t.values[lo:hi]).astype("timedelta64[s]").astype(float)
        if not np.all(step == float(d.dt_s)) or (
                pd.Timestamp(t[i0]) - pd.Timestamp(start)).total_seconds() >= float(d.dt_s):
            raise ValueError(f"{site}: window {start} is not on a uniform "
                             f"{d.dt_s} s cadence starting that day")
        sl, ssl = slice(lo, hi), slice(i0, hi)
        t = t[sl]
        n = len(t)
        score = np.arange(lo, hi) >= i0
        if soil_spinup_days is not None and soil_spinup_days < 0:
            raise ValueError(f"soil_spinup_days must be >= 0 (0 = cold start); "
                             f"got {soil_spinup_days}")
        nsp = (_SOIL_SPINUP_DAYS if soil_spinup_days is None else soil_spinup_days) * spd
        soil_ic = _spun_up_soil_cached(nc, site, lo, nsp) if nsp > 0 else None
    else:
        sl, t, n = _year_slice(site, t, year_lo, year_hi)
        ssl, score = sl, np.ones(n, dtype=bool)
        soil_ic = None
    return _prepare(site, nc, d, sl, ssl, t, n, score, stress_b0, sw_scheme, canopy,
                    vcmax_scale, slope_scale, site_tables, soil_ic)


# Soil spin-up before every window (user 2026-12-10, votes V21/V22/V29): one year
# of the default big-leaf lane, forced by the observed driver; its soil T, psi and
# theta profiles start BOTH schemes (controlled comparison).
_SOIL_SPINUP_DAYS = 365


def _spun_up_soil_cached(nc: str, site: str, lo: int, nsteps: int) -> tuple:
    """Cache key is the driver's resolved path, mtime and size (vote V34), so a
    replaced driver file is never answered from a stale spin-up."""
    st = os.stat(nc)
    return _spun_up_soil(os.path.realpath(nc), st.st_mtime_ns, st.st_size,
                         site, lo, nsteps)


@functools.lru_cache(maxsize=None)
def _spun_up_soil(nc: str, _mtime_ns: int, _size: int, site: str, lo: int,
                  nsteps: int) -> tuple:
    """Soil ``(T_soil, psi_soil, theta_soil)`` after ``nsteps`` steps of the
    default big-leaf lane (scales 1, cold start at the first observed SWC) that
    end at driver step ``lo``.  When the driver does not reach back that far the
    ``nsteps`` steps starting at ``lo`` are used instead (forcing cycled: for
    365 days, the spin-up ends on the window's calendar date one year later, a
    day off after a 29 February).  Cached per process
    (vote V30); the result does not depend on the scheme being run.  Raises on a
    non-uniform cadence (V33) or any reverted/held spin-up step (V32)."""
    d = read_ec_site_driver(nc)
    t = pd.DatetimeIndex(xr.open_dataset(nc)["time"].values)
    a = lo - nsteps if lo >= nsteps else lo
    if a + nsteps > len(t):
        raise ValueError(f"{site}: {nsteps} soil spin-up steps do not fit the driver "
                         f"before or after step {lo}")
    sl = slice(a, a + nsteps)
    # preceding forcing: the spin-up must also join the window start on cadence
    end = a + nsteps + 1 if a + nsteps == lo and lo < len(t) else a + nsteps
    step = np.diff(t.values[a:end]).astype("timedelta64[s]").astype(float)
    if not np.all(step == float(d.dt_s)):
        raise ValueError(f"{site}: soil spin-up steps {a}..{a + nsteps} are not on a "
                         f"uniform {d.dt_s} s cadence")
    ctx = _prepare(site, nc, d, sl, sl, t[sl], nsteps,
                   np.ones(nsteps, dtype=bool), False, "ryu", "two_leaf", 1.0, 1.0,
                   False, None)
    final, emits = jax.jit(lambda s, x: jax.lax.scan(ctx["step"], s, x))(
        ctx["state0"], ctx["xs"])
    nrev = int(np.sum(np.asarray(emits[-1]) > 0))
    if nrev:
        raise FloatingPointError(f"{site}: {nrev} of {nsteps} soil spin-up steps "
                                 "reverted or held; no soil IC produced")
    return final.T_soil, final.psi_soil, final.theta_soil


def _year_slice(site, t, year_lo, year_hi):
    yr = t.year.to_numpy()
    idx = np.nonzero((yr >= year_lo) & (yr <= year_hi))[0]
    if idx.size == 0:
        raise ValueError(f"{site}: no steps in [{year_lo}, {year_hi}]")
    # With a strictly-increasing axis the year-filtered rows are contiguous; assert
    # it (defense in depth) so the slice below never straddles a gap.
    if not np.all(np.diff(idx) == 1):
        raise ValueError(
            f"{site}: year window [{year_lo}, {year_hi}] selects a non-contiguous "
            "span of the time axis; refusing to run")
    sl = slice(int(idx[0]), int(idx[-1] + 1))
    return sl, t[sl], len(t[sl])


def _prepare(site, nc, d, sl, ssl, t, n, score, stress_b0, sw_scheme, canopy,
             vcmax_scale, slope_scale, site_tables, soil_ic=None) -> dict:
    phys = ec_site_physics(site)
    tex = _texture_lookup(site, _DEFAULT_TEXTURE_CSV)
    # stress_b0=False keeps the Ball-Berry cuticular intercept unstressed (the
    # validated default: a live canopy sustains a baseline transpiration; a
    # dormant/deciduous canopy self-limits via LAI -> 0).
    is_clmml = canopy == "clmml"
    if is_clmml:
        win = jax.tree_util.tree_map(lambda a: a[ssl], d.canopy_params)
        vc = _site_mean_vcmax25(d._replace(canopy_params=win))
        if vc is None:
            raise ValueError(f"{site}: no finite Vcmax25 in the window for CLM-ML")
        pft = clm_pft_for_site(d.igbp, d.climate)
        cc = CLMMLCanopyConfig(pft_clm=pft, turbulence_scheme="rsl_bonan",
                               stomatal_model="ball_berry",
                               vcmax25_override=vc * vcmax_scale).validate()
        tables = _clmml_site_tables(d.canopy_params, ssl) if site_tables else None
        params = _clmml_land_params(d.canopy_params, _CLMML_SAI)
        lat = jnp.asarray([np.rad2deg(d.lat_rad)])
    else:
        cc = TwoLeafCanopyConfig(max_iters=30, stress_b0=stress_b0, sw_scheme=sw_scheme)
        d = _scale_two_leaf_params(d, vcmax_scale, vcmax_scale, slope_scale, slope_scale)
        params = d.canopy_params
        lat = None
    land = _build_land_config(
        cc, soil="auto", bottom_bc="free_drainage", depth_m=phys["soil_depth_m"],
        root_depth=phys["root_depth"], z_ref=phys["z_ref"], texture=tex)

    grid = make_soil_grid(land.soil_grid)
    znode = np.asarray(grid.z_node)

    Ts = np.asarray(d.T_soil_top).ravel()[sl]
    th = np.asarray(d.theta_soil).ravel()[sl]
    tr, tsat = float(land.hydraulics.theta_r), float(land.hydraulics.theta_sat)
    T_init = float(Ts[np.isfinite(Ts)][0])
    theta_init = float(np.clip(th[np.isfinite(th)][0], tr + 1e-3, tsat - 1e-3))
    state0 = init_multilayer_land_state(
        1, land, T_init=T_init, theta_init=theta_init,
        TgC_init=T_init - constants.T_freeze)
    if soil_ic is not None:
        T_ic, psi_ic, theta_ic = soil_ic
        if T_ic.shape != state0.T_soil.shape:
            raise ValueError(f"{site}: spun-up soil {T_ic.shape} does not match the "
                             f"run's soil column {state0.T_soil.shape}")
        state0 = state0._replace(T_soil=T_ic, psi_soil=psi_ic, theta_soil=theta_ic)

    def step(state, xs):
        f, p, doy = xs
        ns, _r, _c, out = step_multilayer_land_with_diagnostics(
            state, f, land, 1.0, d.dt_s, lat=lat, carbon_state=None,
            doy=doy, land_params=p)
        if (jax.tree_util.tree_structure(ns)
                == jax.tree_util.tree_structure(state)):
            rev = _any_nonfinite(ns)             # revert to last good state on NaN
            safe = jax.tree_util.tree_map(
                lambda a, b: jnp.where(rev, b, a) if _is_array_leaf(a) else a,
                ns, state)
        else:
            # CLM-ML cold start grows the carry (canopy_state None -> CanopyState):
            # no same-structure state to revert to, so a poisoned cold start is fatal.
            if bool(_any_nonfinite(ns)):
                raise FloatingPointError(
                    f"{site}: CLM-ML cold-start step produced a non-finite state")
            rev, safe = jnp.asarray(False), ns
        # A held column already kept its state, but ``out`` still carries its
        # rejected fallback fluxes; emit it as reverted, never as model output.
        held = jnp.any(out.held) if out.held is not None else jnp.array(False)
        rev = rev | held
        m = lambda v: jnp.where(rev, jnp.array(jnp.nan), v)
        ustar = jnp.sqrt(jnp.sqrt(out.tau_x ** 2 + out.tau_y ** 2)
                         / jnp.maximum(f.rho_lowest, 1e-3))
        _nan = jnp.full_like(out.lhflx, jnp.nan)
        lec = out.LE_canopy if out.LE_canopy is not None else _nan
        les = out.LE_soil if out.LE_soil is not None else _nan
        # Mask the emitted soil profile too (not just the fluxes): a reverted step
        # otherwise emits the frozen previous profile, which the plotter would read
        # as a real flat value.  ``reverted`` records where the model blew up so a
        # failure is distinguishable from merely-missing observations.
        emit = (m(out.gpp), m(out.lhflx), m(lec), m(les), m(out.shflx),
                m(ustar), m(safe.theta_soil[0]), rev.astype(jnp.float32))
        return safe, emit

    xs = (jax.tree_util.tree_map(lambda a: a[sl], d.forcing),
          jax.tree_util.tree_map(lambda a: a[sl], params), d.doy[sl])
    ctx = dict(site=site, canopy=canopy, is_clmml=is_clmml, step=step,
               state0=state0, xs=xs, n=n, t=t, nc=nc, d=d, sl=sl, land=land,
               znode=znode, tsat=tsat, tr=tr, sw_scheme=sw_scheme,
               vcmax_scale=vcmax_scale, slope_scale=slope_scale,
               clmml_pft=(pft if is_clmml else None),
               clmml_tables=(tables if is_clmml else None), score=score)
    ctx.update(_observations(nc, d, sl, n))
    return ctx


# The eager CLM-ML step recompiles three closure-built ``lax.scan`` /
# ``fori_loop`` bodies (soil Richards + Thomas sweeps) EVERY step: measured 24
# compiles and +168 process memory maps per step, so a run dies with "LLVM ...
# Cannot allocate memory" at the 65,530-map limit after ~350 steps (half-hourly
# 12-day windows = 576).  Dropping the compilation caches returns the map count to
# its start value (measured 1354); the cost is one re-trace (~3700 compiles).
_CLMML_CLEAR_EVERY = 200
_CLMML_STEPS = [0]            # eager CLM-ML steps since process start


def simulate(ctx: dict, xs=None) -> list:
    """Run the site forward; returns the 8 emitted series as numpy arrays
    (gpp [umol/m2/s], le, le_canopy, le_soil, h, ustar, theta profile, reverted).
    ``xs`` overrides the prepared per-step inputs (same structure)."""
    step, state0, n = ctx["step"], ctx["state0"], ctx["n"]
    xs = ctx["xs"] if xs is None else xs
    if ctx["is_clmml"]:
        # ponytail: eager per-step loop (CLM-ML host-side structure reads); switch
        # to lax.scan once the CLM-ML per-step structure is de-hosted.
        # The slope lives in a process-global table: install THIS run's value for
        # the run only, and restore the table afterwards.
        _install_clmml_site_tables(ctx["clmml_pft"], ctx["slope_scale"],
                                   ctx["clmml_tables"])
        try:
            state, emits = state0, []
            for i in range(n):
                state, e = step(state, jax.tree_util.tree_map(lambda a: a[i], xs))
                emits.append([np.asarray(v) for v in e])
                _CLMML_STEPS[0] += 1           # process-wide: caches outlive a run
                if _CLMML_STEPS[0] % _CLMML_CLEAR_EVERY == 0:
                    jax.block_until_ready(state)
                    jax.clear_caches()
        finally:
            _install_clmml_site_tables(ctx["clmml_pft"], 1.0, None)
        out = [np.stack(v) for v in zip(*emits)]
    else:
        _f, out = jax.jit(lambda s, x: jax.lax.scan(step, s, x))(state0, xs)
    out = [np.asarray(a) for a in out]
    out[0] = out[0].ravel() / _GC_PER_UMOL_CO2                 # gC/m2/s -> umol/m2/s
    return out


def _observations(nc, d, sl, n) -> dict:
    """Raw tower obs and the closure-corrected LE/H for the window."""
    obs = {k: np.asarray(d.obs[k]).ravel()[sl] for k in d.obs}
    # Energy-balance-closure-corrected turbulent fluxes (FLUXNET ET_CORR/H_CORR);
    # ET_CORR is mm/day -> W/m2 via L_v(TA)/86400 at the site air temperature.  Mask only clearly-corrupt DAYTIME
    # closure ratios (ET>1) so nighttime (ratio undefined at ET~0) is not masked.
    raw = xr.open_dataset(nc)
    def rawslice(name):
        return (np.asarray(raw[name].values).ravel()[sl]
                if name in raw.data_vars else np.full(n, np.nan))
    def _inrange(a, bounds):
        lo, hi = bounds
        return np.where(np.isfinite(a) & (a >= lo) & (a <= hi), a, np.nan)
    # Range-mask FIRST so fill sentinels (e.g. -9999) and gross outliers become NaN
    # and can never leak into the band; the nighttime ET~0 ratio is left alone.
    etc = _inrange(rawslice("ET_CORR"), _ET_RANGE_MM_DAY)
    et = _inrange(rawslice("ET"), _ET_RANGE_MM_DAY)
    hcorr = _inrange(rawslice("H_CORR"), _H_RANGE_W_M2)
    ratio = np.where(et > 1.0, etc / np.maximum(et, 1e-6), np.nan)
    bad = np.isfinite(ratio) & ((ratio < 0.3) | (ratio > 3.0))
    ta_kelvin = np.asarray(d.forcing.T_lowest).ravel()[sl]
    le_obs_corr = (np.where(bad, np.nan, etc)
                   * np.asarray(latent_heat_vaporization(ta_kelvin)) / 86400.0)
    h_obs_corr = np.where(bad, np.nan, hcorr)
    return dict(obs=obs, le_obs_corr=le_obs_corr, h_obs_corr=h_obs_corr)


def write_output(ctx: dict, out: list, out_path: str) -> str:
    """Write the evaluation NetCDF the plotter reads; returns ``out_path``."""
    gpp, le, lec, les, h, ustar, theta_p, reverted = out
    d, sl, n, t, obs = ctx["d"], ctx["sl"], ctx["n"], ctx["t"], ctx["obs"]
    le_obs_corr, h_obs_corr = ctx["le_obs_corr"], ctx["h_obs_corr"]
    site, canopy, land = ctx["site"], ctx["canopy"], ctx["land"]
    ds = xr.Dataset(
        {"gpp_mod": ("time", gpp), "le_mod": ("time", le.ravel()),
         "le_canopy": ("time", lec.ravel()), "le_soil": ("time", les.ravel()),
         "h_mod": ("time", h.ravel()), "ustar_mod": ("time", ustar.ravel()),
         "theta_prof": (("time", "z"), theta_p),
         "gpp_obs": ("time", obs.get("gpp_umol", np.full(n, np.nan))),
         "le_obs": ("time", obs.get("le_wm2", np.full(n, np.nan))),
         "le_obs_corr": ("time", le_obs_corr),
         "h_obs": ("time", obs.get("h_wm2", np.full(n, np.nan))),
         "h_obs_corr": ("time", h_obs_corr),
         "ustar_obs": ("time", obs.get("ustar", np.full(n, np.nan))),
         "swc_obs": ("time", np.asarray(d.theta_soil).ravel()[sl]),
         "lai": ("time", np.asarray(d.canopy_params.LAI).ravel()[sl]),
         "reverted": ("time", reverted.ravel()),
         "score": ("time", ctx["score"].astype(float)),     # 0 = spin-up
         "valid": ("time", (np.asarray(d.valid).ravel()[sl].astype(bool)
                            & ctx["score"]).astype(float))},
        coords={"time": t.values, "z": ctx["znode"]})
    ds.attrs.update(site=site, dt_s=float(d.dt_s), pft=str(getattr(d, "pft", "?")),
                    canopy_sw_scheme=ctx["sw_scheme"], canopy=canopy,
                    vcmax_scale=float(ctx["vcmax_scale"]),
                    slope_scale=float(ctx["slope_scale"]),
                    theta_sat=ctx["tsat"], theta_r=ctx["tr"],
                    theta_fc=float(land.theta_fc), theta_wp=float(land.theta_wp))
    # Lossless zlib: keeps the checked-in example outputs small without changing values.
    ds.to_netcdf(out_path, encoding={v: {"zlib": True, "complevel": 5} for v in ds.data_vars})
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="FLUXNET site ID, e.g. DE-Hai")
    ap.add_argument("--out", required=True, help="output NetCDF path")
    ap.add_argument("--driver-dir", required=True,
                    help="directory holding <SITE>_driver_v2[_gapfree|_etcorr].nc")
    ap.add_argument("--year-lo", type=int, default=0, help="first calendar year")
    ap.add_argument("--year-hi", type=int, default=9999, help="last calendar year")
    ap.add_argument("--stress-b0", action="store_true",
                    help="legacy: also stress the Ball-Berry cuticular intercept")
    ap.add_argument("--canopy-sw-scheme", choices=VALID_SW_SCHEMES, default="ryu",
                    help="canopy shortwave partition: ryu (default) or two_stream "
                         "(Sellers two-stream with CLM5 per-PFT leaf optics)")
    ap.add_argument("--canopy", choices=CANOPY_SCHEMES, default="two_leaf",
                    help="surface canopy scheme: two_leaf (big-leaf, default) or "
                         "clmml (CLM-ML multilayer, eager, slow)")
    ap.add_argument("--vcmax-scale", type=float, default=1.0,
                    help="multiply the scheme's Vcmax25 (1.0 = no-op)")
    ap.add_argument("--start", default=None,
                    help="short-window mode: first scored day (YYYY-MM-DD)")
    ap.add_argument("--ndays", type=int, default=0, help="scored days (with --start)")
    ap.add_argument("--spinup-days", type=int, default=0,
                    help="unscored days before --start (with --start)")
    ap.add_argument("--no-site-tables", action="store_true",
                    help="CLM-ML keeps its stock clumping / leaf optics "
                         "(before/after check of the site-input fix)")
    ap.add_argument("--slope-scale", type=float, default=1.0,
                    help="multiply the scheme's Ball-Berry stomatal slope (1.0 = no-op)")
    args = ap.parse_args()
    p = run_evaluation(args.site, args.out, args.driver_dir,
                       args.year_lo, args.year_hi, stress_b0=args.stress_b0,
                       sw_scheme=args.canopy_sw_scheme, canopy=args.canopy,
                       vcmax_scale=args.vcmax_scale, slope_scale=args.slope_scale,
                       start=args.start, ndays=args.ndays, spinup_days=args.spinup_days,
                       site_tables=not args.no_site_tables)
    ds = xr.open_dataset(p)
    print(f"saved {p}  n={ds.dims['time']}  site={ds.attrs['site']} pft={ds.attrs['pft']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
