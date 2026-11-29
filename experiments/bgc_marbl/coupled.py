"""MARBL coupled to the legoESM ocean as ONE differentiable function.

The production driver (``scripts/run/run_omip_core2.py --biogeo marbl``) couples the 32-tracer MARBL
to the ocean through host-side hooks (``MARBLRunner.before_step`` / ``after_step``).  That is the
right shape for long forward runs, but a hook that mutates ``self.bgc`` cannot be differentiated.
This module composes the SAME three operators,

    ocean physics step      LatLonCGridOceanModel._step_impl      (exports mass fluxes and K_v)
    tracer transport        biogeochemistry.transport.TracerTransporter.step
    sources and sinks       biogeochemistry.marbl.driver3d.marbl_step_3d

into a pure function of the MARBL parameters, so that ``jax.grad`` runs through physics,
advection, implicit vertical mixing and biogeochemistry together.  It is used by
``gradcheck_coupled.py`` (automatic differentiation against centred finite differences) and is
the building block for gradient-based calibration on the coupled model.

Nothing here changes the ocean core or the MARBL port; everything is imported.
"""
from __future__ import annotations

import os
import sys
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _checkout import use_this_checkout   # noqa: E402

use_this_checkout()                       # an installed older legoesm must not shadow this checkout

import jax                                # noqa: E402
import jax.numpy as jnp                   # noqa: E402
import numpy as np                        # noqa: E402

from legoesm.ocean.biogeochemistry.marbl.config import TRACER_NAMES, MarblConfig, MarblTracers   # noqa: E402
from legoesm.ocean.biogeochemistry.marbl.driver3d import Marbl2DForcing, marbl_step_3d          # noqa: E402
from legoesm.ocean.biogeochemistry.omip_hooks import _C_D, _RHO_A, _to_centre                   # noqa: E402
from legoesm.ocean.biogeochemistry.transport import TracerTransporter                           # noqa: E402

# (name, lower, upper, target).  ``target`` None: a scalar field of MarblConfig.  Otherwise the
# parameter is a MULTIPLIER on that field, applied to every autotroph at once when the field is a
# tuple.  Same twelve as experiments/bgc_marbl/legacy/bgc_calibration/marbl_calib.py.
SPEC = (
    ("m_PCref", 0.5, 2.0, "PCref_per_day"),
    ("m_alphaPI", 0.5, 2.0, "alphaPI_per_day"),
    ("m_thetaN_max", 0.5, 2.0, "thetaN_max"),
    ("m_kFe", 0.3, 3.0, "kFe"),
    ("m_kNO3", 0.3, 3.0, "kNO3"),
    ("m_z_umax", 0.5, 2.0, "z_umax_0_per_day"),
    ("m_mort", 0.5, 2.0, "mort_per_day"),
    ("m_agg_min", 0.3, 3.0, "agg_rate_min"),
    ("f_qsw_par", 0.30, 0.60, None),
    ("Q_10", 1.20, 2.50, None),
    ("z_mort_0_per_day", 0.03, 0.40, None),
    ("z_mort2_0_per_day", 0.10, 1.60, None),
)


class Params(NamedTuple):
    names: tuple
    lo: jnp.ndarray
    hi: jnp.ndarray
    target: tuple
    theta0: jnp.ndarray          # the default (CESM2) point in parameter space


def parameter_set(names=None, cfg: MarblConfig | None = None) -> Params:
    """The calibration parameters that exist on this MarblConfig (optionally a named subset)."""
    cfg = cfg or MarblConfig()
    spec = [e for e in SPEC if hasattr(cfg, e[3] or e[0]) and (names is None or e[0] in names)]
    if names is not None:
        missing = [n for n in names if n not in [e[0] for e in spec]]
        if missing:
            raise KeyError(f"unknown or unavailable parameters: {missing}")
    theta0 = [1.0 if e[3] is not None else float(getattr(cfg, e[0])) for e in spec]
    return Params(tuple(e[0] for e in spec), jnp.array([e[1] for e in spec]), jnp.array([e[2] for e in spec]),
                  tuple(e[3] for e in spec), jnp.array(theta0))


def build_cfg(cfg0: MarblConfig, par: Params, theta) -> MarblConfig:
    """theta -> MarblConfig.  Multipliers scale the default field (each entry of a tuple field)."""
    kw = {}
    for i, (name, tgt) in enumerate(zip(par.names, par.target)):
        if tgt is None:
            kw[name] = theta[i]
        else:
            base = getattr(cfg0, tgt)
            kw[tgt] = tuple(theta[i] * b for b in base) if isinstance(base, tuple) else theta[i] * base
    return cfg0._replace(**kw)


def stack(bgc: MarblTracers):
    return jnp.stack([getattr(bgc, k) for k in TRACER_NAMES])


def unstack(arr) -> MarblTracers:
    return MarblTracers(**{k: arr[i] for i, k in enumerate(TRACER_NAMES)})


def marbl_forcing(sf, shape2d, xco2: float, ifrac=None, dep=None) -> Marbl2DForcing:
    """The column forcing MARBLRunner.after_step builds, as a pure function of the surface forcing."""
    arr = lambda a: jnp.asarray(getattr(a, "data", a))                       # noqa: E731
    sw = arr(sf.sw_down)
    u10_sqr = jnp.hypot(_to_centre(arr(sf.tau_x), shape2d), _to_centre(arr(sf.tau_y), shape2d)) / (_RHO_A * _C_D)
    zero, one = jnp.zeros(shape2d, sw.dtype), jnp.ones(shape2d, sw.dtype)
    dep = dep or dict(dust_flux=zero, iron_flux=zero, nox_flux=zero, nhy_flux=zero)
    return Marbl2DForcing(sw_net=sw, u10_sqr=u10_sqr, atm_press=one, ifrac=zero if ifrac is None else ifrac,
                          xco2=xco2 * one, **dep)


class Coupled:
    """The coupled step, built once per configuration.

    ``every`` physics steps (each followed by tracer transport) make one block, closed by one
    MARBL source/sink step of length ``every * dt`` -- the driver's ``--bgc-every``.
    """

    def __init__(self, model, grid, z_coord, state, *, dt: float, every: int = 1, xco2: float = 400.0,
                 k_bg: float = 1.0e-5, n_iter: int = 50, batch_size: int = 4096, remat: bool = True,
                 cfg0: MarblConfig | None = None):
        if not getattr(model.config, "store_mass_flux", False) or not getattr(model.config, "store_vmix_K", False):
            raise ValueError("the ocean config needs store_mass_flux=True and store_vmix_K=True "
                             "(what --biogeo switches on in run_omip_core2.py)")
        self.model, self.grid, self.z_coord = model, grid, z_coord
        self.dt, self.every, self.xco2 = float(dt), int(every), float(xco2)
        self.n_iter, self.batch_size, self.remat = int(n_iter), int(batch_size), bool(remat)
        self.cfg0 = cfg0 or MarblConfig()
        self.tr = TracerTransporter(grid, z_coord, model.config, state.land_mask.data, k_bg=k_bg)
        self.ocean = jnp.asarray(state.land_mask.data) > 0.5                # legoESM land_mask: 1 = ocean
        self.zt = -jnp.asarray(z_coord.z_full_ref, jnp.float64)
        self.zw = -jnp.asarray(z_coord.z_half_ref, jnp.float64)[1:]
        self.dz = jnp.asarray(z_coord.dz_ref, jnp.float64)
        area = getattr(grid, "area_T", None)
        area = getattr(grid, "area", None) if area is None else area
        self.area = jnp.asarray(getattr(area, "data", area)) * self.ocean
        self.shape2d = tuple(state.T.data.shape[:2])

    # ------------------------------------------------------------------ one block
    def block(self, cfg: MarblConfig, state, c, sf):
        """``every`` x (physics + transport), then one MARBL step.  Returns (state, c, diag)."""
        def phys(carry, _):
            st, cc = carry
            h_old = self.tr.thickness(st)
            st_new = self.model._step_impl(st, self.dt, surface_forcing=sf)
            cc = self.tr.step(cc, h_old, st_new, self.dt)
            return (st_new, cc), None

        (state, c), _ = jax.lax.scan(phys, (state, c), None, length=self.every)
        h_new = self.tr.thickness(state)
        bgc, diag = marbl_step_3d(unstack(c), state.T.data, state.S.data, h_new,
                                  marbl_forcing(sf, self.shape2d, self.xco2),
                                  self.zt, self.zw, self.dz, cfg, self.dt * self.every,
                                  n_iter=self.n_iter, batch_size=self.batch_size)
        c = jnp.where(self.ocean[None, ..., None], stack(bgc), 0.0).astype(c.dtype)
        return state, c, diag

    # ------------------------------------------------------------------ a window
    def run(self, par: Params, theta, state, c, sf, n_blocks: int):
        """Integrate ``n_blocks`` blocks.  Returns (state, tracers, window-mean diagnostics).

        Memory of the backward pass.  A plain scan keeps the full carry (ocean state and 32 tracers)
        of every block: 240 blocks at 90 x 180 x 30 asked for 47 GiB.  With ``remat`` the window is
        cut into about sqrt(n) chunks of about sqrt(n) blocks, both levels rematerialised, so the
        backward pass keeps about 2 sqrt(n) carries instead of n and recomputes each block twice.
        """
        cfg = build_cfg(self.cfg0, par, theta)
        n = int(n_blocks)

        def body(carry, _):
            st, cc = carry
            st, cc, diag = self.block(cfg, st, cc, sf)
            return (st, cc), diag

        add = lambda a, b: jax.tree_util.tree_map(jnp.add, a, b)              # noqa: E731
        total = lambda d: jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), d)   # noqa: E731

        if not self.remat:
            (state, c), diags = jax.lax.scan(body, (state, c), None, length=n)
            return state, c, jax.tree_util.tree_map(lambda x: x / n, total(diags))

        body = jax.checkpoint(body)
        inner = max(1, int(round(n ** 0.5)))
        outer, rest = divmod(n, inner)

        @jax.checkpoint
        def chunk(carry, _):
            carry, diags = jax.lax.scan(body, carry, None, length=inner)
            return carry, total(diags)

        sums = None
        if outer:
            (state, c), d = jax.lax.scan(chunk, (state, c), None, length=outer)
            sums = total(d)
        if rest:
            (state, c), d = jax.lax.scan(body, (state, c), None, length=rest)
            sums = total(d) if sums is None else add(sums, total(d))
        return state, c, jax.tree_util.tree_map(lambda x: x / n, sums)

    # ------------------------------------------------------------------ objectives
    def mean_surface(self, field2d):
        return jnp.sum(field2d * self.area) / jnp.sum(self.area)

    def objectives(self, par: Params, theta, state, c, sf, n_blocks: int, names=("chl",)):
        """Scalars of ONE window, stacked: mean surface chlorophyll (chl), NPP (npp), export at 100 m
        (export), surface oxygen (o2) and surface nitrate (no3)."""
        _, c1, diag = self.run(par, theta, state, c, sf, n_blocks)
        out = []
        for what in names:
            if what == "chl":
                out.append(self.mean_surface(diag.Chl_surf))
            elif what == "npp":
                out.append(self.mean_surface(jnp.sum(diag.NPP, axis=0)) * 86400.0)      # mmol C m-2 d-1
            elif what == "export":
                out.append(self.mean_surface(diag.POC_flux_100m) * 86400.0)
            elif what == "o2":
                out.append(self.mean_surface(c1[TRACER_NAMES.index("O2"), ..., 0]))
            elif what == "no3":
                out.append(self.mean_surface(c1[TRACER_NAMES.index("NO3"), ..., 0]))
            else:
                raise ValueError(what)
        return jnp.stack(out)

    def objective(self, par: Params, theta, state, c, sf, n_blocks: int, what: str = "chl"):
        return self.objectives(par, theta, state, c, sf, n_blocks, (what,))[0]


# ------------------------------------------------------------------------------------ a small test ocean
def small_ocean(resolution: str = "16x32", nlev: int = 10, H_max: float = 3000.0, dt: float = 1800.0,
                physics: str = "minimal", spinup_steps: int = 4, precision: str = "fp64"):
    """A wind- and light-forced lat-lon box of the production model class, for tests on a laptop.

    Returns (model, grid, z_coord, state, surface_forcing).  The state has taken ``spinup_steps``
    steps, so it carries velocities, mass fluxes and a diffusivity (and a constant pytree).
    """
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel, seed_mass_flux_carry
    from legoesm.ocean.state import OceanSurfaceForcing
    from legoesm.runtime.precision import apply_precision
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.run import run_omip
    apply_precision(precision)
    grid, z_coord, config, model, _ = run_omip._create_setup(
        grid_type="latlon", resolution=resolution, nlev=nlev, H_max=H_max, physics_preset=physics,
        water_type="II", implicit_vertical_mixing=True, no_gm_redi=True)
    config = config._replace(store_mass_flux=True, store_vmix_K=True)
    model = LatLonCGridOceanModel(grid, z_coord, config)
    state = seed_mass_flux_carry(run_omip._init_rest_state("latlon", grid, z_coord, H_max), True)
    lat = np.asarray(getattr(grid, "lat", None) if getattr(grid, "lat", None) is not None else grid.lat_centers)
    n_lat, n_lon = state.T.data.shape[:2]
    lat2 = np.broadcast_to(lat.reshape(n_lat, -1)[:, :1], (n_lat, n_lon))
    lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)[None, :]
    dtype = state.T.data.dtype
    sf = OceanSurfaceForcing(
        sw_down=jnp.asarray(220.0 * np.cos(lat2) ** 2 * (1.0 + 0.2 * np.cos(lon)), dtype),
        q_net=jnp.zeros((n_lat, n_lon), dtype),
        tau_x=jnp.asarray(0.1 * np.cos(3.0 * lat2) * (1.0 + 0.3 * np.sin(lon)), dtype),
        tau_y=jnp.asarray(0.02 * np.sin(2.0 * lat2) * np.cos(lon), dtype))
    for _ in range(int(spinup_steps)):
        state = model.step(state, dt, surface_forcing=sf)
    return model, grid, z_coord, state, sf


def seed_tracers(state, z_coord, dtype=jnp.float64) -> MarblTracers:
    """MARBLRunner's uniform start (no initial files): crude inorganic values and small living seeds."""
    from types import SimpleNamespace
    from legoesm.ocean.biogeochemistry.marbl_hooks import _seed_state
    ocean = np.asarray(state.land_mask.data) > 0.5
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return _seed_state(SimpleNamespace(bgc_init_dir=None), tuple(state.T.data.shape), ocean,
                           np.asarray(z_coord.z_full_ref), dtype)
