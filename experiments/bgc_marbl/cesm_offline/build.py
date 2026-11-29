"""Set-up shared by the run, gradient-check and calibration scripts.

Builds the grid, mask, forcing, initial state and iron deposition with the
NumPy model's own functions, then hands them to the JAX model.
"""
from __future__ import annotations

import glob
import os
import sys

NUMPY_MODEL = os.environ.get("NUMPY_MODEL_DIR", "/work/bb1596/b384036/b384036/CESM_1dcolumn")
LEGOESM_ROOT = os.environ.get("LEGOESM_ROOT", "/work/bb1596/b384036/diffESM/legoesm_main_nov10")
OUT = os.environ.get("JAX_OFFLINE_OUT", "/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output")
os.environ.setdefault("MARBL_FORCING_SRC", "cesm2")


def setup_paths(verbose=True):
    """Import legoESM from LEGOESM_ROOT (not from an older installed copy) and the NumPy model."""
    root = os.path.abspath(LEGOESM_ROOT)
    for k in [k for k in sys.modules if k == "legoesm" or k.startswith("legoesm.")]:
        del sys.modules[k]
    sys.path[:] = [p for p in sys.path if not (os.path.isdir(os.path.join(p, "legoesm")) and root not in os.path.abspath(p))]
    for finder in list(sys.meta_path):                       # editable installs of other checkouts
        mapping = getattr(finder, "MAPPING", None) or getattr(type(finder), "MAPPING", None)
        if isinstance(mapping, dict) and "legoesm" in mapping:
            mapping.pop("legoesm", None)
    pk = sorted(glob.glob(os.path.join(root, "packages", "*")))
    for d in pk:
        if os.path.isdir(os.path.join(d, "legoesm")):
            sys.path.insert(0, d)
    if not pk and os.path.isdir(os.path.join(root, "src", "legoesm")):
        sys.path.insert(0, os.path.join(root, "src"))
    if NUMPY_MODEL not in sys.path:
        sys.path.insert(0, NUMPY_MODEL)
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.ocean.biogeochemistry.marbl import interface
    if verbose:
        print(f"legoESM MARBL from {os.path.dirname(interface.__file__)}")
        print(f"NumPy model from   {NUMPY_MODEL}")
        print(f"JAX devices        {jax.devices()}")
    if root not in os.path.abspath(interface.__file__):
        print(f"WARNING: legoESM was imported from outside {root}")


class World:
    """Grid, masks, monthly forcing, target/initial state, dust, observations hooks."""

    def __init__(self, res=4.0, nz=None, synthetic=False, year0=1995, year1=2014, verbose=True):
        import numpy as np
        import marbl1d as m1
        import marbl_global as mg
        from . import model as M
        self.np, self.m1, self.mg, self.M = np, m1, mg, M
        self.res, self.synthetic, self.verbose = res, synthetic, verbose
        self.full = os.environ.get("JAXOFF_FULLDEPTH", "") == "1"
        woa40 = None
        if self.full:
            # Full-depth grid. Its forcing, mask and carbon caches must not collide with the
            # 2000 m caches of the NumPy model (their names carry only the resolution), so
            # everything the NumPy functions cache goes to a separate folder.
            depth = float(os.environ.get("JAXOFF_DEPTH", "5400"))
            nz = nz or 60
            if not synthetic:
                g40 = mg.global_grid(res=res)
                woa40 = (g40.zc, mg.fetch_woa_global(g40, verbose=False))
            self.store = os.path.join(OUT, f"fulldepth_{res:g}deg_nz{nz}")
            os.makedirs(self.store, exist_ok=True)
            mg.OUT = self.store
            g = mg.global_grid(res=res, H=depth, nz=nz)
            print(f"full-depth grid: {nz} levels to {depth:g} m; NumPy-model caches in {self.store}")
        else:
            self.store = None
            g = mg.global_grid(res=res, nz=nz)
        self.g = g
        if synthetic:
            wet3 = mg.synthetic_mask(g)
        else:
            import marbl_cesm2 as c2
            wet3 = c2.ocean_mask(g, verbose=verbose)
        self.masks = masks = mg.build_masks(wet3)
        self.solver = mg.BarotropicSolver(g, masks, verbose=verbose)
        clim = [y for y in range(year0, year0 + 5) if y <= year1]
        self.clim_years = clim
        self.forc = mg.GlobalForcing(g, masks, range(year0, year1 + 1), res,
                                     climatology_years=clim, verbose=verbose, store=self.store)
        if synthetic:
            self.clim = mg._synthetic_months(g, masks, self.solver)
            self.forc._data, self.forc._cache_year = self.clim, "clim"
            self.woa = {k: np.repeat(np.repeat(
                m1.initial_conditions(g.zc, "BATS")[mg.IDX[k]][:, None, None], g.ny, 1), g.nx, 2)
                for k in mg.WOA_TRACERS}
        else:
            self.clim = self.forc.use_climatology(self.solver)
            if woa40 is None:
                self.woa = mg.fetch_woa_global(g, verbose=verbose)
            else:                                 # WOA from the existing 2000 m cache, held constant below it
                z40, w40 = woa40
                self.woa = {k: mg._interp_levels(z40, np.asarray(v, float), np.minimum(g.zc, z40[-1]))
                            for k, v in w40.items() if np.ndim(v) == 3}
        mids = 365.0 / 12.0 * (np.arange(12) + 0.5)
        fs = [self.forc.at(float(t), cyclic=True) for t in mids]
        TS = (np.mean([f["T"] for f in fs], axis=0), np.mean([f["S"] for f in fs], axis=0))
        self.Ctar = mg.initial_state(g, masks, self.woa, TS=TS, verbose=verbose)
        self.dust = mg.dust_field(g, verbose=verbose)
        self.extra = self._cesm2_extras(year0, clim[-1]) if os.environ.get("JAXOFF_CESM2", "") == "1" else {}
        sponge = None
        if self.full:
            if not synthetic:
                self._cesm2_state(year0)
            width = float(os.environ.get("JAXOFF_SPONGE_DEG", "5"))
            tau = float(os.environ.get("JAXOFF_SPONGE_TAU", "30"))
            dist = np.minimum(g.lat_c - mg.LAT0, mg.LAT1 - g.lat_c)
            sponge = np.clip(1.0 - dist / width, 0.0, 1.0) / tau
            print(f"no interior restoring; sponge of {width:g} deg at 74S and 64N, {tau:g} d at the wall")
        self.static = M.make_static(g, masks, self.Ctar, self.dust, mg.RESTORE_W, sponge=sponge)
        self.names = M.tracer_names()
        assert list(self.names) == list(m1.TRACERS), "tracer order of the two models differs"
        dlat, dlon = abs(g.lat_c[1] - g.lat_c[0]), abs(g.lon_c[1] - g.lon_c[0])
        a = (6.371e6 ** 2 * np.deg2rad(dlon) * (np.sin(np.deg2rad(g.lat_c + dlat / 2))
                                                - np.sin(np.deg2rad(g.lat_c - dlat / 2))))[:, None]
        self.area = np.where(masks["col"], a * np.ones((1, g.nx)), 0.0)
        if verbose:
            print(f"grid {g.ny} x {g.nx} x {g.nz} at {res:g} deg, {int(masks['col'].sum())} wet columns, "
                  f"{int(wet3.sum())} wet cells")

    def _cesm2_state(self, year):
        """Replace the initial / target state by CESM2's own January fields of `year`."""
        import marbl_cesm2 as c2
        from . import cesm2_fields as cf
        np, ix, wet3 = self.np, self.mg.IDX, self.masks["wet3"]
        old = {t: self.Ctar[ix[t]].copy() for t in ("spC", "diatC", "diazC")}

        def put(tr, f):
            self.Ctar[ix[tr]] = np.where(np.isfinite(f) & wet3, np.maximum(f, 0.0), self.Ctar[ix[tr]]) * wet3

        n = 0
        for var, tr in cf.STATE_MAP:
            try:
                put(tr, cf.snapshot(var, self.g, year, 1, OUT, verbose=self.verbose)); n += 1
            except Exception as exc:
                print(f"    CESM2 {var} not used ({type(exc).__name__}: {exc}); keeping the default for {tr}")
        try:                                                   # oxygen is only in the annual files, if at all
            root = os.path.join(os.path.dirname(os.path.normpath(c2.CESM2_ROOT)), "Oyr")
            put("O2", cf.snapshot("o2", self.g, year, 0, OUT, root=root, verbose=self.verbose)); n += 1
        except Exception as exc:
            print(f"    CESM2 o2 (annual) not used ({type(exc).__name__}); oxygen starts from WOA, constant below 2000 m")
        for a, b in (("DIC_ALT_CO2", "DIC"), ("ALK_ALT_CO2", "ALK")):
            self.Ctar[ix[a]] = self.Ctar[ix[b]]
        quota = dict(spC=("spP", "spFe", "spCaCO3"), diatC=("diatP", "diatFe", "diatSi"), diazC=("diazP", "diazFe"))
        for c, deps in quota.items():                          # keep the default element ratios
            r = self.Ctar[ix[c]] / np.maximum(old[c], 1e-12)
            for dname in deps:
                self.Ctar[ix[dname]] = self.Ctar[ix[dname]] * np.where(old[c] > 1e-9, r, 1.0)
        print(f"  initial and target state from CESM2 January {year}: {n} fields")

    def _cesm2_extras(self, y0, y1):
        """Iron target, iron deposition and shortwave from CESM2 itself (JAXOFF_CESM2=1)."""
        np, g, ix = self.np, self.g, self.mg.IDX
        wet3, col = self.masks["wet3"], self.masks["col"]
        if self.synthetic:                       # stand-ins, to exercise the code path without files
            fe = np.repeat(self.Ctar[ix["Fe"]][None] * 1.2, 12, 0)
            iron = np.repeat(self.dust[None] * 2.0, 12, 0)
            sw = np.full((12, g.ny, g.nx), 150.0)
        else:
            from . import cesm2_fields as cf
            fe = cf.climatology("dfe", g, y0, y1, OUT, self.verbose)
            iron = cf.climatology("fsfe", g, y0, y1, OUT, self.verbose)
            sw = cf.climatology("rsntds", g, y0, y1, OUT, self.verbose)
        fe = np.where(np.isfinite(fe), fe, self.Ctar[ix["Fe"]][None]) * wet3[None]
        iron = np.maximum(np.where(np.isfinite(iron), iron, self.dust[None]), 0.0) * col[None]
        sw = np.maximum(np.nan_to_num(sw, nan=0.0), 0.0) * col[None]
        self.Ctar[ix["Fe"]] = fe.mean(axis=0)
        a = self.area if hasattr(self, "area") else None
        if self.verbose:
            print(f"  CESM2 extras: surface Fe target mean {fe[:, 0][:, col].mean():.3f} nM, iron deposition mean "
                  f"{iron[:, col].mean():.4f} (analytic field: {self.dust[col].mean():.4f}) umol m-2 d-1, "
                  f"shortwave mean {sw[:, col].mean():.1f} W m-2")
        return dict(Fe=fe.astype(np.float32), iron=iron.astype(np.float32), sw=sw.astype(np.float32))

    # forcing ---------------------------------------------------------------
    def _flow(self, y0, y1, d):
        """(solver, monthly CESM2 wo at cell centres, eddy velocities or None) when JAXOFF_WO=1, else None.

        JAXOFF_EDDY=1 adds CESM2's parameterised mesoscale transport (msftmzmpa), 2 adds the submesoscale one too.
        """
        if os.environ.get("JAXOFF_WO", "") != "1":
            return None
        from . import flowfix as ff
        if not hasattr(self, "_levelsolver"):
            self._levelsolver = ff.LevelSolver(self.g, self.masks, verbose=self.verbose)
        if self.synthetic:                        # stand-in target, to exercise the code path
            w = [self.mg.continuity_w(self.np.asarray(d["U"][i], float), self.np.asarray(d["V"][i], float), self.g, self.masks)
                 for i in range(12)]
            wo = self.np.stack([0.25 * (x[:-1] + x[1:]) for x in w])
        else:
            from . import cesm2_fields as cf
            wo = cf.climatology("wo", self.g, y0, y1, OUT, self.verbose)
        eddy, mode = None, os.environ.get("JAXOFF_EDDY", "")
        if mode in ("1", "2"):
            from . import eddy as ed
            if self.synthetic:
                psi = ed.synthetic_psi(self.g)
            else:
                psi = ed.streamfunction(["msftmzmpa"] + (["msftmzsmpa"] if mode == "2" else []), self.g, y0, y1, OUT, self.verbose)
            vstar, wstar, psi_m = ed.velocities(self.np.asarray(psi, float), self.g, self.masks)
            eddy = (vstar, wstar)
            if self.verbose:
                print(ed.describe(psi_m, wstar, ff.w_to_interfaces(self.np.asarray(wo, float).mean(0), self.g), self.g, self.masks), flush=True)
        return self._levelsolver, wo, eddy

    def climatology(self):
        return self.M.make_forcing(self.clim, self.g, self.masks, cyclic=True, extra=self.extra, dust=self.dust,
                                   flow=self._flow(self.clim_years[0], self.clim_years[-1], self.clim))

    def year(self, y):
        if self.synthetic:
            return self.climatology()
        self.forc.prepare_year(y, self.solver)
        d = dict(self.forc.load_year(y))
        return self.M.make_forcing(d, self.g, self.masks, cyclic=False, extra=self.extra, dust=self.dust,
                                   flow=self._flow(y, y, d))

    def settings(self, forcing, dt, **kw):
        nsub, cmax = self.M.courant_substeps(forcing, self.static.geo, dt)
        if self.verbose:
            print(f"dt {dt} d: largest Courant number {cmax:.2f} -> {nsub} advection sub-step(s)")
        if self.extra:
            kw.setdefault("fe_tau", float(os.environ.get("JAXOFF_FE_TAU", "30")))
            kw.setdefault("sw_forcing", os.environ.get("JAXOFF_SW", "cesm2") == "cesm2")
            if self.verbose:
                print(f"CESM2 iron and light: Fe nudged with {kw['fe_tau']:g} d, CESM2 iron deposition, "
                      f"shortwave from {'CESM2 rsntds' if kw['sw_forcing'] else 'the analytic formula'}")
        if os.environ.get("JAXOFF_DIURNAL", "") == "1":
            kw.setdefault("diurnal", True)
            if self.verbose:
                print("light: day-night cycle imposed on the daily-mean shortwave")
        if self.full:
            kw.setdefault("tau_relax", 1.0e30)
        if os.environ.get("JAXOFF_KH"):
            kw["Kh"] = float(os.environ["JAXOFF_KH"]) * 86400.0
        if os.environ.get("JAXOFF_TAU_RELAX"):
            kw["tau_relax"] = float(os.environ["JAXOFF_TAU_RELAX"])
        return self.M.Settings(dt=dt, nsub=nsub, **kw)

    # state -----------------------------------------------------------------
    tag = ""                      # set to e.g. "light_" to keep an experiment's files apart

    def restart_path(self, extra=""):
        return os.path.join(OUT, f"jaxglobal_cesm2_{self.res:g}deg_{self.tag}{extra}restart.npz")

    def initial(self, source="auto"):
        """'auto': JAX restart if present, else the observed initial state.
        'obs': observed initial state. 'numpy': the NumPy model's restart. Or a path."""
        np = self.np
        info = dict(spinup_done=0, year=0, month=0)
        path = None
        if source == "auto" and os.path.exists(self.restart_path()):
            path = self.restart_path()
        elif source == "numpy":
            path = os.path.join(self.mg.OUT, f"global{self.mg._sfx()}_{self.res:g}deg_restart.npz")
        elif source not in ("auto", "obs"):
            path = source
        if path is None:
            return self.Ctar.copy(), info
        z = np.load(path)
        C = np.asarray(z["C"], float)
        if C.shape != self.Ctar.shape:
            raise RuntimeError(f"{path}: state {C.shape} does not fit the grid {self.Ctar.shape}")
        if path == self.restart_path():
            info = dict(spinup_done=int(z["spinup_done"]), year=int(z["year"]),
                        month=int(z["month"]) if "month" in z.files else 0)
        print(f"initial state from {path}: {info['spinup_done']} spin-up years done, last full year "
              f"{info['year']}, {info.get('month', 0)} months into the next")
        return C, info

    def area_mean(self, f):
        np = self.np
        return float((np.asarray(f) * self.area).sum() / self.area.sum())

    def n_inventory(self, C):
        """Fixed nitrogen in the model domain [1e15 mol]: nutrients, DON and plankton at 16:117."""
        np, ix = self.np, self.mg.IDX
        n = (C[ix["NO3"]] + C[ix["NH4"]] + C[ix["DON"]] + C[ix["DONr"]]
             + 16.0 / 117.0 * (C[ix["spC"]] + C[ix["diatC"]] + C[ix["diazC"]] + C[ix["zooC"]]))
        return float((np.asarray(n) * self.g.V).sum() * 1e-18)

    def summary(self, C, acc):
        """Global numbers that say where the run is (same definitions as spinup_metrics)."""
        np, ix = self.np, self.mg.IDX
        col = self.masks["col"]
        k1k = int(np.argmin(np.abs(self.g.zc - 1000.0)))
        deep = np.asarray(C[ix["NO3"]][k1k])
        w = np.where(col & (deep > 0), self.area, 0.0)
        total = self.area.sum()
        return dict(
            chl_surf=self.area_mean(acc["chl_surf"]), no3_surf=self.area_mean(acc["NO3_surf"]),
            fe_surf=self.area_mean(acc["Fe_surf"]), o2_200=self.area_mean(acc["O2_200"]),
            no3_deep=float((deep * w).sum() / max(w.sum(), 1e-30)),
            n_inv=self.n_inventory(C),
            npp_PgC=float((np.asarray(acc["NPP"]) * self.area).sum() * 12e-18 * 365.0),
            export_PgC=float((np.asarray(acc["POC_100"]) * self.area).sum() * 12e-18 * 365.0),
            fco2_PgC=float((np.asarray(acc["fco2"]) * self.area).sum() * 12e-18 * 365.0),
            pco2=self.area_mean(acc["pco2"]), wet_frac=float(self.area.sum() / total))


def month_edges(nsteps):
    return [int(round(k * nsteps / 12.0)) for k in range(13)]
