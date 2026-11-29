"""The calibration cost of the NumPy model, written in JAX.

Same fitted quantities as
/work/bb1596/b384036/b384036/CESM_1dcolumn/calibrate_global.py:
latitude-band means of annual-mean surface chlorophyll and of the 0-100 m
layer means of NO3, PO4, SiO3 and O2 (optionally NPP), standardised by the
observational uncertainty and passed through a Huber loss.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

BANDS = [
    ("Southern Ocean  (<50S)", (-80, -50)),
    ("S subtrop gyre  (40-15S)", (-40, -15)),
    ("equatorial      (5S-5N)", (-5, 5)),
    ("N subtrop gyre  (15-40N)", (15, 40)),
    ("subpolar N      (>45N)", (45, 70)),
]
FIT_TRACERS = ("NO3", "PO4", "SiO3", "O2")
SIGMA_FRAC = dict(NO3=0.15, PO4=0.15, SiO3=0.20, O2=0.10, chl=0.30, NPP=0.25)
SIGMA_FLOOR = dict(NO3=0.3, PO4=0.05, SiO3=1.0, O2=5.0, chl=0.02, NPP=10.0)

# The twelve parameters of the derivative-free fit (output/params_p_fit3.json),
# under their MarblConfig names. Bounds are factors on the CESM2 default.
DEFAULT_PARAMS = {
    "PCref_per_day:sp": (1 / 3, 3), "PCref_per_day:diat": (1 / 3, 3),
    "z_umax_0_per_day:sp": (1 / 3, 3), "z_umax_0_per_day:diat": (1 / 3, 3),
    "kFe:sp": (1 / 4, 4), "kFe:diat": (1 / 4, 4),
    "agg_rate_min:sp": (1 / 4, 4), "parm_POC_diss": (1 / 3, 3),
    "z_mort2_0_per_day": (1 / 3, 3), "Q_10": (0.7, 1.5),
    "gQsi_max": (1 / 2, 2), "parm_SiO2_diss": (1 / 3, 3),
}


def make_predict(world, zmax=100.0, with_npp=False):
    """predict(C, acc) -> vector of fitted quantities (JAX), and their keys."""
    g, area, names = world.g, world.area, list(world.names)
    Wb, bands = [], []
    for b, (lo, hi) in BANDS:
        sel = ((g.lat_c >= lo) & (g.lat_c <= hi))[:, None] * area
        if sel.sum() > 0:
            Wb.append(sel / sel.sum()); bands.append(b)
    Wb = jnp.asarray(np.stack(Wb))                          # (nb, ny, nx)
    k = g.zc <= zmax
    if not k.any():
        k[0] = True
    wz = jnp.asarray(np.where(k, g.dz, 0.0) / g.dz[k].sum())[:, None, None]
    keys = [f"chl::{b}" for b in bands] + [f"{t}::{b}" for t in FIT_TRACERS for b in bands]
    if with_npp:
        keys += [f"NPP::{b}" for b in bands]
    bm = lambda F: jnp.sum(Wb * F[None], axis=(1, 2))        # noqa: E731

    def predict(C, acc):
        out = [bm(acc["chl_surf"])]
        for t in FIT_TRACERS:
            out.append(bm(jnp.sum(C[names.index(t)] * wz, axis=0)))
        if with_npp:
            out.append(bm(acc["NPP"] * 12e-3 * 365.0))
        return jnp.concatenate(out)

    return predict, keys, bands


GRID_SIGMA = dict(logchl=(0.0, 0.13), NO3=(0.15, 0.3), PO4=(0.15, 0.05), SiO3=(0.20, 1.0), O2=(0.10, 5.0),
                  NPP=(0.25, 2.0), POC_100=(0.25, 0.3))      # (fraction of the value, floor)


def make_predict_grid(world, zmax=100.0, fields=("logchl", "NO3", "PO4", "SiO3", "O2", "NPP", "POC_100")):
    """Cell-by-cell maps: log10 surface chlorophyll, 0-100 m nutrients and oxygen, NPP and export.

    Returns predict(C, acc) -> (nfield, ny, nx), the field names, and the weights
    (area fraction of each wet cell, so every field has total weight 1).
    """
    g, names = world.g, list(world.names)
    k = g.zc <= zmax
    wz = jnp.asarray(np.where(k, g.dz, 0.0) / g.dz[k].sum())[:, None, None]
    wt = np.broadcast_to(world.area / world.area.sum(), (len(fields),) + world.area.shape).copy()

    def predict(C, acc):
        out = []
        for f in fields:
            if f == "logchl":
                out.append(jnp.log10(acc["chl_surf"] + 0.01))
            elif f in ("NPP", "POC_100"):
                out.append(acc[f])
            else:
                out.append(jnp.sum(C[names.index(f)] * wz, axis=0))
        return jnp.stack(out)

    return predict, list(fields), wt


def grid_sigma(y, fields):
    return np.stack([np.maximum(GRID_SIGMA[f][0] * np.abs(y[i]), GRID_SIGMA[f][1]) for i, f in enumerate(fields)])


def observations_grid(world, fields, zmax=100.0):
    """WOA layer means on the model grid for the tracer fields (no gridded chlorophyll or rates here)."""
    g = world.g
    k = g.zc <= zmax
    wz = (np.where(k, g.dz, 0.0) / g.dz[k].sum())[:, None, None]
    y = np.stack([np.sum(np.asarray(world.woa[f], float) * wz, axis=0) for f in fields])
    ok = np.isfinite(y) & (world.area[None] > 0)
    y = np.where(ok, y, 0.0)
    return y, grid_sigma(y, fields), ok


def observations(world, keys, verbose=True):
    """Observed values and uncertainties in the order of `keys`, from the NumPy model's loaders."""
    import calibrate_global as cg
    obs_chl = cg.chl_observations(world.g, world.area, verbose=verbose)
    obs_woa, _ = cg.woa_layer_obs(world.g, world.masks, world.area, world.woa, verbose=verbose)
    obs_npp = cg.npp_observations(world.g, world.area, verbose=verbose) if any(k.startswith("NPP") for k in keys) else {}
    y, s = [], []
    for key in keys:
        q, b = key.split("::")
        v, sg = obs_chl[b] if q == "chl" else obs_npp[b] if q == "NPP" else obs_woa[(q, b)]
        y.append(v); s.append(sg)
    return np.asarray(y, float), np.asarray(s, float)


def twin_sigma(y, keys):
    return np.array([max(SIGMA_FRAC[k.split("::")[0]] * abs(v), SIGMA_FLOOR[k.split("::")[0]])
                     for v, k in zip(y, keys)])


def huber(r, c=3.0):
    a = jnp.abs(r)
    return jnp.where(a <= c, 0.5 * r ** 2, c * (a - 0.5 * c))


class Spec:
    """Maps the unit cube to parameter values (log-uniform between the bounds)."""

    def __init__(self, cfg, params=None):
        from . import model as M
        self.M = M
        params = params or DEFAULT_PARAMS
        self.keys = list(params)
        self.ref = np.array([M.get_param(cfg, k) for k in self.keys])
        self.lo = self.ref * np.array([params[k][0] for k in self.keys])
        self.hi = self.ref * np.array([params[k][1] for k in self.keys])
        self.u0 = np.log(self.ref / self.lo) / np.log(self.hi / self.lo)

    def values(self, u):
        return jnp.asarray(self.lo) * jnp.exp(u * jnp.asarray(np.log(self.hi / self.lo)))

    def cfg(self, cfg, u):
        v = self.values(u)
        return self.M.with_params(cfg, {k: v[i] for i, k in enumerate(self.keys)})

    def as_dict(self, u):
        return {k: float(x) for k, x in zip(self.keys, np.asarray(self.values(jnp.asarray(u))))}
