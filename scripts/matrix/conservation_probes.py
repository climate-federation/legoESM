"""Dycore conservation probes (importable; the dycore acceptance gate's tier 1).

Each probe integrates ONE dycore for a short fp64 run with every conservation
fixer OFF and returns a :class:`ProbeResult`:

* ``solver`` -- the fully-qualified class (or stepping function) the probe
  ACTUALLY stepped, read off the instantiated object, so the gate can check a
  probe still exercises the core the registry says it covers;
* ``variant`` -- the configuration that matters for the identity (e.g. the
  FV3 duo ``hydrostatic`` switch);
* ``mass_rel_max`` / ``energy_rel_max`` -- the MAXIMUM over every step of
  ``|X(t) - X(0)| / |X(0)|`` (end-step cancellation cannot hide drift), plus
  the end-step values for reference.

The probes run in fp64 only: :func:`require_x64` refuses to run otherwise and
:func:`integrate` checks every floating leaf of the state is float64 before
and after the run (an fp32 initial condition runs the first step in fp32 and
shows up as a spurious ~1e-7 mass jump -- the matrix's
``_state_run_precision`` promotion is applied to every state here).

Where the atmosphere test matrix has a diagnostic for a core
(``scripts/matrix/run_atmosphere_test_matrix.py``: ``_pe_total_energy``,
``_latlon_pe_energy_fn``, ``_mpas_pe_energy_fn``, ``_duo_pe_energy_fn``) the
probe uses THAT function, so the probe and the matrix measure the same energy.
The cube probes are built on the FV3 duo core through the matrix's own
adapters (``scripts/matrix/_cube_duo_adapters.py``).

``scripts/matrix/check_conservation_all.py`` is the CLI;
``tests/dycore_gate/`` is the gate.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants

# ---------------------------------------------------------------------------
# Result record + common integration loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeResult:
    name: str
    solver: str
    variant: str
    mass_rel_max: float
    energy_rel_max: float
    mass_rel_end: float
    energy_rel_end: float
    n_steps: int
    wall: float
    x64: bool
    status: str = "OK"
    notes: str = ""
    #: "exact" = the core's total-energy integral; "proxy" = an approximate
    #: form (a regression tripwire only, NOT an energy-conservation claim);
    #: "none" = no valid diagnostic: the reported energy drift is
    #: informational and NOT gated (open debt)
    energy_diagnostic: str = "exact"
    #: the stepped state differs from the initial one (a no-op step fails)
    state_changed: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def require_x64() -> None:
    """Refuse to run the probes outside fp64 (a fp32 run measures rounding)."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "conservation probes need fp64: set JAX_ENABLE_X64=1 before "
            "importing jax (jax.config.jax_enable_x64 is False)")


def solver_id(obj) -> str:
    """``module.QualName`` of a class, an instance's class, or a function."""
    target = obj if isinstance(obj, type) or inspect.isfunction(obj) \
        else type(obj)
    return f"{target.__module__}.{target.__qualname__}"


_WIDE = {jnp.dtype(jnp.float32): jnp.float64,
         jnp.dtype(jnp.float16): jnp.float64,
         jnp.dtype(jnp.complex64): jnp.complex128}


def promote_fp64(state):
    """The matrix's fp64 run-precision promotion (``_state_run_precision``):
    every real floating leaf to float64, complex leaves to complex128."""
    require_x64()

    def _up(x):
        if isinstance(x, jax.Array) and x.dtype in _WIDE:
            return x.astype(_WIDE[x.dtype])
        return x
    return jax.tree.map(_up, state)


def assert_fp64_state(state, where: str) -> None:
    bad = sorted({str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(state)
                  if hasattr(leaf, "dtype")
                  and jnp.issubdtype(leaf.dtype, jnp.inexact)
                  and leaf.dtype not in (jnp.float64, jnp.complex128)})
    if bad:
        raise TypeError(f"{where}: non-fp64 inexact state leaves {bad}")


def rel_drift(initial: float, value: float) -> float:
    """``|value - initial| / |initial|``; NaN for a non-finite value or a
    zero baseline (a zero baseline has no relative drift: the probe is
    wrong, and NaN fails every budget)."""
    if not (math.isfinite(initial) and math.isfinite(value)) or initial == 0.0:
        return math.nan
    return abs(value - initial) / abs(initial)


def _components(x) -> tuple[float, ...]:
    return tuple(float(v) for v in x) if isinstance(x, (tuple, list)) \
        else (float(x),)


def _latch_max(current: float, new: float) -> float:
    """Running max that LATCHES NaN (a transient NaN cannot be forgotten)."""
    if math.isnan(current) or math.isnan(new):
        return math.nan
    return max(current, new)


def _differs(a, b) -> bool:
    return any(not np.array_equal(np.asarray(x), np.asarray(y))
               for x, y in zip(jax.tree_util.tree_leaves(a),
                               jax.tree_util.tree_leaves(b))
               if hasattr(x, "dtype"))


def integrate(name: str, *, solver: str, variant: str, state,
              step: Callable, diags: Callable, n_steps: int, dt: float,
              notes: str = "", energy_diagnostic: str = "exact") -> ProbeResult:
    """Step ``n_steps`` times, tracking the max relative mass/energy drift
    over EVERY step.  ``diags(state) -> (mass, energy)``; ``energy`` may be a
    tuple of separately conserved quantities (e.g. ocean heat, salt): its
    drift is the max over the components, so they cannot cancel.

    ``step`` must be a bound method of an instance of ``solver`` (or the
    caller verifies a function step itself), so the reported solver is the
    one that stepped."""
    require_x64()
    if not (isinstance(n_steps, int) and n_steps >= 1 and dt > 0):
        raise ValueError(f"{name}: need n_steps >= 1 and dt > 0")
    if energy_diagnostic not in ("exact", "proxy", "none"):
        raise ValueError(f"{name}: energy_diagnostic {energy_diagnostic!r}")
    owner = getattr(step, "__self__", None)
    if owner is not None and solver_id(owner) != solver:
        raise RuntimeError(f"{name}: step is bound to {solver_id(owner)}, "
                           f"reported solver is {solver}")
    assert_fp64_state(state, f"{name} initial state")
    state0 = state
    m0, *_ = _components(diags(state)[0])
    e0 = _components(diags(state)[1])
    m_max = e_max = 0.0
    m_rel = e_rel = 0.0
    t0 = time.time()
    for _ in range(n_steps):
        state = step(state, dt)
        m_d, e_d = diags(state)
        m_rel = rel_drift(m0, _components(m_d)[0])
        e_rel = 0.0
        for a, b in zip(e0, _components(e_d), strict=True):
            e_rel = _latch_max(e_rel, rel_drift(a, b))
        m_max = _latch_max(m_max, m_rel)
        e_max = _latch_max(e_max, e_rel)
    jax.block_until_ready(jax.tree.leaves(state))
    wall = time.time() - t0
    assert_fp64_state(state, f"{name} final state")
    if not all(bool(np.all(np.isfinite(np.asarray(x))))
               for x in jax.tree_util.tree_leaves(state)
               if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)):
        m_max = e_max = math.nan       # NaN anywhere in the state fails
    return ProbeResult(name=name, solver=solver, variant=variant,
                       mass_rel_max=m_max, energy_rel_max=e_max,
                       mass_rel_end=m_rel, energy_rel_end=e_rel,
                       n_steps=n_steps, wall=wall, x64=True, notes=notes,
                       energy_diagnostic=energy_diagnostic,
                       state_changed=_differs(state0, state))


def _matrix():
    """The atmosphere test matrix module (its energy diagnostics are reused)."""
    import scripts.matrix.run_atmosphere_test_matrix as matrix
    return matrix


# ---------------------------------------------------------------------------
# Atmosphere shallow water
# ---------------------------------------------------------------------------

def probe_sw_spectral(n_steps=20, dt=600.0):
    from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
        SpectralShallowWaterModel,
        SpectralSWConfig,
        spectral_to_grid,
        williamson_test2_spectral,
    )
    from legoesm.grids.gaussian import create_gaussian_grid
    grid = create_gaussian_grid(n_max=21)
    state = promote_fp64(williamson_test2_spectral(grid))
    model = SpectralShallowWaterModel(grid, SpectralSWConfig())
    area = grid.grid_area

    def diags(st):
        gp = spectral_to_grid(st, grid)
        h, u, v = gp['h'], gp['u'], gp['v']
        mass = jnp.sum(h * area)
        e = (jnp.sum(0.5 * (u**2 + v**2) * h * area)
             + 0.5 * constants.g * jnp.sum(h**2 * area))
        return mass, e

    return integrate("sw_spectral", solver=solver_id(model), variant="T21",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W2, T21")


def probe_sw_latlon(n_steps=20, dt=300.0):
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig,
        CGridLatLonShallowWaterModel,
        williamson_test2_cgrid,
    )
    from legoesm.grids.latlon import create_latlon_grid
    grid = create_latlon_grid(n_lat=72, radius=constants.R_earth,
                              omega=constants.Omega)
    state = promote_fp64(williamson_test2_cgrid(grid))
    model = CGridLatLonShallowWaterModel(grid, CGridLatLonShallowWaterConfig(
        fix_mass=False, anchor_mass_to_initial=False))
    m = _matrix()
    area = jnp.asarray(grid.area, jnp.float64)

    def diags(st):
        # the matrix's C-grid energy: face-weighted (TRiSK) KE * h + g h^2/2
        d = m._modon_energy_enstrophy_latlon(st, grid)
        return jnp.sum(st.h * area), d["energy_total_E"]

    return integrate("sw_latlon", solver=solver_id(model), variant="72x144",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W2, 72x144, fixers off")


def probe_sw_mpas(n_steps=20, dt=600.0):
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterConfig,
        MPASShallowWaterModel,
    )
    from legoesm.core.operators_voronoi import kinetic_energy_cell
    from legoesm.grids.voronoi import create_voronoi_mesh

    from tests.atmosphere.shallow_water.test_cases.williamson_mpas import (
        williamson_test2_mpas,
    )
    mesh = create_voronoi_mesh(subdivision_level=4)
    state = promote_fp64(williamson_test2_mpas(mesh))
    model = MPASShallowWaterModel(mesh, MPASShallowWaterConfig(
        fix_mass=False, anchor_mass_to_initial=False, fix_energy=False))
    area = jnp.asarray(mesh.areaCell, jnp.float64)

    def diags(st):
        h, u, h_s = st.h.data, st.u.data, st.h_s.data
        ke = jnp.sum(kinetic_energy_cell(u, mesh) * h * area)
        pe = 0.5 * constants.g * jnp.sum(((h + h_s)**2 - h_s**2) * area)
        return jnp.sum(h * area), ke + pe

    return integrate("sw_mpas", solver=solver_id(model), variant="ico4",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W2, subdiv-4, fixers off")


def probe_sw_cubed_sphere(n_steps=6, dt=None):
    """FV3 duo km=1 shallow-water stepper (the cube matrix's SW lane) on
    Williamson 2, C24, the deck's outer step (dt_atmos 3600 s, n_split 7)."""
    from legoesm.core.fv3_duo_stepper import advance_duo_outer_step

    from scripts.matrix._cube_duo_adapters import build_duo_sw
    m = _matrix()
    duo = build_duo_sw(2, 24)
    # the adapter's step closure must call THIS function (closure cell
    # identity, not a name in bytecode)
    cv = inspect.getclosurevars(duo.step)
    stepped = {**cv.nonlocals, **cv.globals}.get("advance_duo_outer_step")
    if stepped is not advance_duo_outer_step:
        raise RuntimeError("build_duo_sw's step no longer calls "
                           "legoesm.core.fv3_duo_stepper.advance_duo_outer_step")
    state = promote_fp64(duo.state)

    def diags(st):
        h = duo.h(st)
        d = m._modon_energy_enstrophy_cube(st, duo)
        return float(np.sum(h * duo.area)), d["energy_total_E"]

    return integrate("sw_cubed_sphere", solver=solver_id(advance_duo_outer_step),
                     variant="km=1 C24", state=state, step=duo.step,
                     diags=diags, n_steps=n_steps,
                     dt=duo.dt if dt is None else dt,
                     notes=f"W2; {duo.note}")


# ---------------------------------------------------------------------------
# Atmosphere hydrostatic 3D PE
# ---------------------------------------------------------------------------

def probe_pe_spectral(n_steps=20, dt=600.0):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig,
        SpectralPrimitiveEquationModel,
        isothermal_rest_state_spectral,
        spectral_pe_to_grid,
    )
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_gaussian_grid(n_max=21)
    sigma = create_sigma_coordinate(8)
    state = promote_fp64(isothermal_rest_state_spectral(
        grid, sigma, perturbation_amplitude=0.1))
    model = SpectralPrimitiveEquationModel(grid, sigma, SpectralPEConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    area = grid.grid_area

    def diags(st):
        gp = spectral_pe_to_grid(st, grid, sigma)
        ps = gp['p_s']
        ke = 0.5 * (gp['u']**2 + gp['v']**2)
        phis = jnp.zeros_like(ps)
        return (jnp.sum(ps * area) / constants.g,
                m._pe_total_energy(gp['T'], ke, ps, phis, sigma, area))

    return integrate("pe_spectral", solver=solver_id(model), variant="T21L8",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes="isothermal rest + 0.1 K noise, T21/8L, fixers off")


def probe_pe_latlon(n_steps=20, dt=30.0):
    # Lat-lon C-grid PE is CFL-limited at poles where dx -> 0;
    # at 36x72 with the default polar filter dt=30 s is the stable bound.
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_latlon
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_latlon_grid(n_lat=36, radius=constants.R_earth,
                              omega=constants.Omega)
    sigma = create_sigma_coordinate(8)
    # the matrix's lat-lon PE path: cell-centre IC -> C-grid state
    state = promote_fp64(hydrostatic_to_cgrid(
        held_suarez_init_latlon(grid, sigma, T_init=280.0), grid))
    model = CGridLatLonPrimitiveEquationModel(
        grid, sigma, CGridLatLonPrimitiveEquationConfig(
            fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    energy = m._latlon_pe_energy_fn(grid, sigma)
    area = jnp.asarray(grid.area, jnp.float64)

    def diags(st):
        return jnp.sum(st.p_s * area) / constants.g, energy(st)

    return integrate("pe_latlon", solver=solver_id(model), variant="36x72L8",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes="HS isothermal rest IC (no forcing), fixers off")


def probe_pe_mpas(n_steps=20, dt=300.0):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
        MPASPrimitiveEquationModel,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=4)
    sigma = create_sigma_coordinate(8)
    state = promote_fp64(held_suarez_init_mpas(mesh, sigma, T_init=280.0))
    model = MPASPrimitiveEquationModel(mesh, sigma, MPASPrimitiveEquationConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    energy = m._mpas_pe_energy_fn(mesh, sigma)
    area = jnp.asarray(mesh.areaCell, jnp.float64)

    def diags(st):
        return jnp.sum(st.p_s.data * area) / constants.g, energy(st)

    return integrate("pe_mpas", solver=solver_id(model), variant="ico4L8",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes="HS isothermal rest IC (no forcing), fixers off")


def _duo_probe(name: str, *, hydrostatic: bool, n_steps: int):
    """FV3 duo ``FV3DuoDynamicsModel`` on the matrix's C36 CAM6-L32 deck
    (``build_duo_hydro``: dt_atmos 1920 s, n_split 8), DCMIP16 baroclinic
    wave.  ``hydrostatic=False`` rebuilds the SAME deck with the model's
    nonhydrostatic switch (the driver's ``model_type='nonhydrostatic'`` arm:
    one solver, a static switch)."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel

    from scripts.matrix._cube_duo_adapters import build_duo_hydro
    m = _matrix()
    duo = build_duo_hydro(36, perturbed=True)
    model, dt = duo.model, duo.dt
    if not hydrostatic:
        model = FV3DuoDynamicsModel(
            duo.grid, model.config._replace(hydrostatic=False))
        state = model.dcmip16_initial_state(
            do_pert=True, use_dcmip2016_perturbation=True)
    else:
        state = duo.state
    if bool(model.config.hydrostatic) != hydrostatic:
        raise RuntimeError(f"{name}: built hydrostatic="
                           f"{model.config.hydrostatic}, wanted {hydrostatic}")
    energy = m._duo_pe_energy_fn(duo)
    area = duo.area
    sl = slice(duo.grid.ng, duo.grid.ng + duo.grid.n)

    def diags(b):
        # air mass from the model's own delp (hydrostatic and NH alike)
        delp = np.asarray(b["state"]["delp"], np.float64)[:, sl, sl, :]
        return float(np.sum(delp.sum(-1) * area)), energy(b)

    cfg = model.config
    variant = f"hydrostatic={cfg.hydrostatic} km={cfg.km} eta={cfg.eta} C36"
    note = duo.note if hydrostatic else duo.note.replace(
        "hydrostatic,", "NONHYDROSTATIC,")
    if not hydrostatic:
        note += ("; energy = FV3 hydrostatic te0_2d form (no NH energy "
                 "diagnostic is ported: w KE and delz PE are not counted)")
    return integrate(name, solver=solver_id(model), variant=variant,
                     state=promote_fp64(state), step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt, notes=note,
                     energy_diagnostic="exact" if hydrostatic else "proxy")


def probe_pe_cubed_sphere(n_steps=12):
    return _duo_probe("pe_cubed_sphere", hydrostatic=True, n_steps=n_steps)


def probe_nh_cubed_sphere(n_steps=12):
    return _duo_probe("nh_cubed_sphere", hydrostatic=False, n_steps=n_steps)


# ---------------------------------------------------------------------------
# Ocean 3D
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _fp64_policy():
    """The ocean matrix's precision policy (``run_ocean_test_matrix`` sets
    ``PrecisionPolicy.fp64()``): without it the ocean step re-casts its state
    to the default fp32 storage dtype.  Restored on exit."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(old)


def _ocean_diags(state, z, area):
    """Total volume (mass) and, SEPARATELY, the heat (sum T h A) and salt
    (sum S h A) contents (the "energy" components: drift is the max of the
    two, so heat and salt errors cannot cancel).  Rest-state ocean probes
    measure only the dynamics' at-rest conservation; KE/PE are not tracked."""
    from legoesm.ocean.vertical import compute_layer_thickness
    eta, temp, salt = state.eta.data, state.T.data, state.S.data
    mask = state.land_mask.data
    h_k = compute_layer_thickness(eta, state.H_bathy.data, z,
                                  min_water_column_m=1.0)
    area = jnp.asarray(area)
    m_col = mask[..., None]
    a_col = area[..., None]
    vol = jnp.sum(h_k * m_col * a_col)
    heat = jnp.sum(temp * h_k * m_col * a_col)
    salt_c = jnp.sum(salt * h_k * m_col * a_col)
    return vol, (heat, salt_c)


def probe_ocean_cubed_sphere(n_steps=20, dt=600.0):
    with _fp64_policy():
        return _probe_ocean_cubed_sphere(n_steps, dt)


def _probe_ocean_cubed_sphere(n_steps, dt):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_cubed_sphere(12)
    z = create_ocean_z_star(8, H_max=4000.0)
    state = promote_fp64(rest_state_ocean(grid, z))
    model = OceanModel(grid, z, OceanConfig(use_conservation_fixer=False))
    return integrate("ocean_cubed_sphere", solver=solver_id(model),
                     variant="C12L8", state=state, step=model.step,
                     diags=lambda s: _ocean_diags(s, z, grid.area),
                     n_steps=n_steps, dt=dt,
                     notes="rest state, mass=volume, energy=max(heat, salt) content drift")


def probe_ocean_latlon(n_steps=20, dt=600.0):
    with _fp64_policy():
        return _probe_ocean_latlon(n_steps, dt)


def _probe_ocean_latlon(n_steps, dt):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_latlon_grid(n_lat=36, radius=constants.R_earth,
                              omega=constants.Omega)
    z = create_ocean_z_star(8, H_max=4000.0)
    state = promote_fp64(rest_state_latlon_cgrid_ocean(grid, z))
    model = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        use_conservation_fixer=False))
    return integrate("ocean_latlon", solver=solver_id(model),
                     variant="36x72L8", state=state, step=model.step,
                     diags=lambda s: _ocean_diags(s, z, grid.area),
                     n_steps=n_steps, dt=dt,
                     notes="rest state, mass=volume, energy=max(heat, salt) content drift")


def probe_ocean_mpas(n_steps=20, dt=600.0):
    with _fp64_policy():
        return _probe_ocean_mpas(n_steps, dt)


def _probe_ocean_mpas(n_steps, dt):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    mesh = create_voronoi_mesh(subdivision_level=3)
    z = create_ocean_z_star(8, H_max=4000.0)
    state = promote_fp64(rest_state_mpas_ocean(mesh, z))
    model = MPASOceanModel(mesh, z, MPASOceanConfig(
        use_conservation_fixer=False))
    return integrate("ocean_mpas", solver=solver_id(model), variant="ico3L8",
                     state=state, step=model.step,
                     diags=lambda s: _ocean_diags(s, z, mesh.areaCell),
                     n_steps=n_steps, dt=dt,
                     notes="rest state, mass=volume, energy=max(heat, salt) content drift")


# ---------------------------------------------------------------------------
# Non-hydrostatic: total energy through the shared NH formula
# ---------------------------------------------------------------------------

def _nh_energy(u, v, w, theta_p, rho_p, hcoord, jacobian, area, lead):
    """``legoesm.core.conservation.compute_nh_energy`` on a non-cube grid.

    That function is written for (6, n, n, nlev) arrays (it broadcasts dz /
    z_full as ``[None, None, None, :]``); ``lead`` leading singleton axes are
    added to every field so a (n_lat, n_lon, nlev) Gaussian field (lead=1) or
    a (nCells, nlev) Voronoi field (lead=2) has that rank.  The formula is
    unchanged: KE + c_v T + g z, weighted rho J dz dA, with
    ``T = (theta_ref + theta') * exner_ref`` and ``z = z_full`` (z*).
    """
    from legoesm.core.conservation import compute_nh_energy

    def f(x):
        return SimpleNamespace(data=x.reshape((1,) * lead + x.shape))

    st = SimpleNamespace(u=f(u), v=f(v), w=f(w),
                         theta_prime=f(theta_p), rho_prime=f(rho_p))
    tm = SimpleNamespace(jacobian=jacobian.reshape((1,) * lead
                                                   + jacobian.shape))
    grid = SimpleNamespace(area=area.reshape((1,) * lead + area.shape))
    return compute_nh_energy(st, grid, hcoord, tm)["total_energy"]


_NH_NOTE = ("energy = compute_nh_energy formula (KE + c_v*theta*exner_ref + "
            "g*z_full, rho J dz dA): APPROXIMATE (T from the reference Exner, "
            "no p' contribution), so energy drift is a PROXY (regression "
            "tripwire, not a conservation claim); "
            "flat terrain (mountain_height=0) so z_full is the physical "
            "height; sponge + del-4 hyperdiffusion ON (matrix TC1 settings)")


def probe_nh_spectral(n_steps=20, n_max=21, nlev=20):
    """Spectral NH (DCMIP-2025 TC1 flat, T21), matrix TC1 settings
    (``run_nonhydrostatic`` spectral arm), fixers off."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralCompressibleEulerModel,
        SpectralNHConfig,
        dcmip25_tc1_init_spectral,
    )
    from legoesm.grids.gaussian import create_gaussian_grid, sh_synthesis_3d, uv_from_vordiv_3d

    grid = create_gaussian_grid(n_max)
    df = SpectralNHConfig._field_defaults["dealiasing_fraction"]
    state, hc, tm = dcmip25_tc1_init_spectral(
        grid, n_levels=nlev, params={"mountain_height": 0.0},
        dealiasing_fraction=df)
    # matrix TC1 (sef=1): dt = max(0.5, 6*21/N), nu4 = 2.338e15*(21/N)^4
    dt = max(0.5, 6.0 * (21.0 / n_max))
    cfg = SpectralNHConfig(
        n_acoustic_substeps=10, semi_implicit_acoustic=True,
        sponge_width=10000.0, sponge_coeff=0.05,
        hyperdiff_coeff=2.338e15 * (21.0 / n_max) ** 4,
        small_earth_factor=1.0, rotating=True,
        fix_mass=False, anchor_mass_to_initial=False,
        dealiasing_fraction=df)
    model = SpectralCompressibleEulerModel(grid, hc, tm, cfg)
    g = model.grid
    jac = tm.jacobian
    area = g.grid_area
    cos3 = g.cos_lat[:, None, None]

    def diags(s):
        u_c, v_c = uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data)
        w = sh_synthesis_3d(g, s.w_hat.data)
        th = sh_synthesis_3d(g, s.theta_prime_hat.data)
        rho_p = sh_synthesis_3d(g, s.jrho_prime_hat.data) / jac[..., None]
        e = _nh_energy(u_c / cos3, v_c / cos3, w, th, rho_p, hc, jac, area, 1)
        return model.compute_dry_mass(s), e

    return integrate("nh_spectral", solver=solver_id(model),
                     variant=f"T{n_max}L{nlev} semi_implicit", state=promote_fp64(state),
                     step=model.step, diags=diags, n_steps=n_steps, dt=dt,
                     notes=f"DCMIP25 TC1 flat, fixers off; {_NH_NOTE}",
                     energy_diagnostic="proxy")


def probe_nh_mpas(n_steps=20, level=4, nlev=20):
    """MPAS NH (DCMIP-2025 TC1 flat), matrix TC1 settings
    (``run_nonhydrostatic`` icosahedral arm), fixers off."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig,
        MPASCompressibleEulerModel,
    )
    from legoesm.core.conservation import compute_nh_dry_mass_mpas
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.grids.voronoi import create_voronoi_mesh

    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas,
    )

    mesh = create_voronoi_mesh(level)
    state, hc, tm = dcmip25_tc1_init_mpas(
        mesh, n_levels=nlev, params={"mountain_height": 0.0})
    dx_mean = float(jnp.sqrt(4.0 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    dt = min(max(0.2, 6.0 * (200.0 / (dx_mean / 1000.0))), 6.0)
    cfg = MPASCompressibleEulerConfig(
        n_acoustic_substeps=10, sponge_width=10000.0, sponge_coeff=0.05,
        nu_del4=dx_mean ** 4 / (48.0 * 3600.0),
        fix_mass=False, anchor_mass_to_initial=False)
    model = MPASCompressibleEulerModel(mesh, hc, tm, cfg)
    area = jnp.asarray(mesh.areaCell, jnp.float64)

    def diags(s):
        # TRiSK cell KE (= 0.5|u|^2); passed as u = sqrt(2 KE), v = 0 so the
        # shared formula's 0.5(u^2+v^2) reproduces it exactly.
        ke = kinetic_energy_cell_3d(s.u.data, mesh)
        u_eq = jnp.sqrt(2.0 * ke)
        e = _nh_energy(u_eq, jnp.zeros_like(u_eq), s.w.data,
                       s.theta_prime.data, s.rho_prime.data, hc,
                       tm.jacobian, area, 2)
        return compute_nh_dry_mass_mpas(s.rho_prime.data, hc, tm, mesh), e

    return integrate("nh_mpas", solver=solver_id(model),
                     variant=f"ico{level}L{nlev}", state=promote_fp64(state),
                     step=model.step, diags=diags, n_steps=n_steps, dt=dt,
                     notes=("DCMIP25 TC1 flat, fixers off; no MPAS NH energy "
                            "function exists, KE = TRiSK kinetic_energy_cell_3d; "
                            + _NH_NOTE),
                     energy_diagnostic="proxy")


def probe_nh_plane(n_steps=20, dt=0.5):
    """Doubly-periodic plane NH core (the driver's plane_compressible_euler),
    the CI warm-bubble deck of tests/validation/test_plane_nh_rising_thermal
    (20x4x20, dx 200 m, Lz 4 km, sponge 0.05/1 km, explicit acoustic, no
    hyperdiffusion) with the mass fixer OFF; 10 s, inside that deck's stable
    window."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import CompressibleEulerConfig
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        PlaneCompressibleEulerModel,
        compute_dry_mass_plane,
        make_flat_plane_terrain_metric,
        make_rest_state,
    )
    from legoesm.grids.plane import create_plane_grid
    from legoesm.grids.vertical import create_height_coordinate

    grid = create_plane_grid(nx=20, ny=4, nlev=20, dx=200.0, dy=200.0,
                             dtype=jnp.float64)
    hc = create_height_coordinate(grid.nlev, H=4000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    model = PlaneCompressibleEulerModel(grid, hc, tm, CompressibleEulerConfig(
        sponge_coeff=0.05, sponge_width=1000.0, hyperdiff_coeff=0.0,
        hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
        semi_implicit_acoustic=False, use_coriolis=False,
        fix_mass=False, anchor_mass_to_initial=False))
    # cos^2 warm bubble (2 K, r = 1 km at x = z = 2 km), rho'/rho = -th'/th
    r = jnp.sqrt(((grid.xc[None, :, None] - 2000.0) / 1000.0) ** 2
                 + ((hc.z_full[None, None, :] - 2000.0) / 1000.0) ** 2)
    th = jnp.broadcast_to(2.0 * jnp.cos(0.5 * jnp.pi * r) ** 2 * (r < 1.0),
                          (grid.ny, grid.nx, grid.nlev))
    base = make_rest_state(grid, hc, dtype=jnp.float64)
    state = promote_fp64(base._replace(
        theta_prime=base.theta_prime.replace(data=th),
        rho_prime=base.rho_prime.replace(data=-hc.rho_ref * th / hc.theta_ref)))
    area = jnp.asarray(grid.area_T, jnp.float64)

    def diags(st):
        e = _nh_energy(st.u.data, st.v.data, st.w.data, st.theta_prime.data,
                       st.rho_prime.data, hc, tm.jacobian, area, 1)
        return compute_dry_mass_plane(st, grid, hc, tm), e

    return integrate("nh_plane", solver=solver_id(model), variant="20x4x20",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt, energy_diagnostic="none",
                     notes=("warm bubble, fixers off; energy NOT gated: the "
                            "compute_nh_energy form (T from the reference "
                            "Exner) reads 1.6e-4 here and is no conserved "
                            "quantity of this core (no plane energy "
                            "diagnostic exists; open debt)"))


# ---------------------------------------------------------------------------
# Legacy cube shallow-water cores (CDGrid / FB / Edge), Williamson 2
# ---------------------------------------------------------------------------

def _sw_energy(h, h_s, u_cc, v_cc, area, g):
    return jnp.sum(area * (0.5 * h * (u_cc ** 2 + v_cc ** 2)
                           + 0.5 * g * ((h + h_s) ** 2 - h_s ** 2)))


def _w2_edge_state(grid, cdgrid):
    """Williamson 2 at edge-midpoint stagger (the iter962 FB-test IC)."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid import FV3EdgeShallowWaterState

    from tests.atmosphere.shallow_water.test_cases.williamson import williamson_test2
    sw = williamson_test2(grid)
    u0 = 2.0 * jnp.pi * grid.radius / (12.0 * 86400.0)
    u_d = cdgrid.cos_angle_edge_x * (u0 * jnp.cos(cdgrid.lat_edge_x))
    v_d = -cdgrid.sin_angle_edge_y * (u0 * jnp.cos(cdgrid.lat_edge_y))
    return FV3EdgeShallowWaterState(h=sw.h.data, u_d=u_d, v_d=v_d,
                                    h_s=sw.h_s.data)


_SW_FIXERS_OFF = dict(use_conservation_fixer=False, fix_mass=False)
# fp64 base grid (cell areas / dx); the C-D grid's 25 corner-critical metrics
# (area_corner, cosa_*, rsin_*, ...) stay float32: create_cubed_sphere_cdgrid's
# metric_dtype defaults to float32 and the models expose no way to set it.
_SW_METRIC_NOTE = "; base grid fp64, 25 C-D corner metrics fp32 (model default)"


def probe_sw_cdgrid(n_steps=20, n=24, dt=600.0):
    from legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid import (
        CDGridShallowWaterConfig,
        CDGridShallowWaterModel,
    )
    from legoesm.core.operators_cdgrid import dgrid_to_center_vector
    from legoesm.grids.cubed_sphere import create_cubed_sphere

    from tests.atmosphere.shallow_water.test_cases.williamson import (
        williamson2_cdgrid_initial_condition,
    )

    model = CDGridShallowWaterModel(
        create_cubed_sphere(n, dtype=jnp.float64),
        CDGridShallowWaterConfig(**_SW_FIXERS_OFF))
    state = promote_fp64(williamson2_cdgrid_initial_condition(model.cdgrid))
    area = jnp.asarray(model.cdgrid.base.area, jnp.float64)

    def diags(s):
        u_cc, v_cc = dgrid_to_center_vector(s.u_d, s.v_d)
        return model.compute_mass(s), _sw_energy(
            s.h, s.h_s, u_cc, v_cc, area, model.config.g)

    return integrate("sw_cdgrid", solver=solver_id(model), variant=f"C{n}",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes=("W2, default config, fixers off; KE from "
                            "corner->centre 4-pt avg (dgrid_to_center_vector)"
                            + _SW_METRIC_NOTE))


def _edge_probe(name, cls_name, *, n, dt, n_steps, duogrid):
    import legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid as m
    from legoesm.core.operators_cdgrid import fv3_d2cc
    from legoesm.grids.cubed_sphere import create_cubed_sphere

    grid = create_cubed_sphere(n, dtype=jnp.float64, use_duogrid=duogrid)
    model = getattr(m, cls_name)(grid, m.CDGridShallowWaterConfig(
        **_SW_FIXERS_OFF))
    state = promote_fp64(_w2_edge_state(grid, model.cdgrid))
    area = jnp.asarray(model.cdgrid.base.area, jnp.float64)

    def diags(s):
        u_cc, v_cc = fv3_d2cc(s.u_d, s.v_d, model.cdgrid)
        return model.compute_mass(s), _sw_energy(
            s.h, s.h_s, u_cc, v_cc, area, model.config.g)

    return integrate(name, solver=solver_id(model),
                     variant=f"C{n}{' duogrid' if duogrid else ''}",
                     state=state, step=model.step, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes=("W2 edge stagger, default config, fixers off; KE "
                            "from edge->centre 2-pt avg (fv3_d2cc)" + _SW_METRIC_NOTE))


def probe_sw_fv3fb(n_steps=10, n=16, dt=300.0):
    # FB entry points are duogrid-only (require_duogrid_fb).
    return _edge_probe("sw_fv3fb", "FV3FBShallowWaterModel", n=n, dt=dt,
                       n_steps=n_steps, duogrid=True)


def probe_sw_fv3edge(n_steps=20, n=24, dt=300.0):
    return _edge_probe("sw_fv3edge", "FV3EdgeShallowWaterModel", n=n, dt=dt,
                       n_steps=n_steps, duogrid=False)


# ---------------------------------------------------------------------------
# Ocean
# ---------------------------------------------------------------------------

def probe_ocean_spectral(n_steps=20, dt=600.0, n_max=21):
    with _fp64_policy():
        return _probe_ocean_spectral(n_steps, dt, n_max)


def _probe_ocean_spectral(n_steps, dt, n_max):
    from legoesm.core.field import Field
    from legoesm.grids.gaussian import create_gaussian_grid, sh_synthesis, sh_synthesis_3d
    from legoesm.ocean.dynamics.spectral_ocean_pe import (
        SpectralOceanModel,
        rest_state_spectral_ocean,
    )
    from legoesm.ocean.state import SpectralOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_gaussian_grid(n_max)
    z = create_ocean_z_star(8, H_max=4000.0)
    # AQUAPLANET (land_lat_threshold=90): with a land mask the spectral
    # ocean is documented unsupported (Gibbs ringing at the coast, issue #99)
    # and loses 4.0e-5 volume / 2.0e-5 heat+salt in 20 steps (T21L8, land
    # poleward of 80 deg, measured 2026-12-01), above the gate's 1e-5
    # ceiling -- recorded as debt in docs/dycore_acceptance.md.
    state = promote_fp64(rest_state_spectral_ocean(
        grid, z, H_max=4000.0, land_lat_threshold=90.0))
    model = SpectralOceanModel(grid, z, SpectralOceanConfig(
        use_conservation_fixer=False))
    g = model.grid
    area = (g.radius ** 2) * g.weights[:, None] * (2.0 * jnp.pi / g.n_lon)

    def diags(s):
        # grid-space view of the spectral state for the shared _ocean_diags
        def as_field(x):
            return Field(data=x, name="x", dims=(), units="")
        view = SimpleNamespace(
            eta=as_field(sh_synthesis(g, s.eta_hat.data).real),
            T=as_field(sh_synthesis_3d(g, s.T_hat.data).real),
            S=as_field(sh_synthesis_3d(g, s.S_hat.data).real),
            H_bathy=as_field(sh_synthesis(g, s.H_bathy_hat.data).real),
            land_mask=s.land_mask_grid)
        return _ocean_diags(view, z, area)

    return integrate("ocean_spectral", solver=solver_id(model),
                     variant=f"T{n_max}L8 aquaplanet", state=state, step=model.step,
                     diags=diags, n_steps=n_steps, dt=dt,
                     notes=("rest state, aquaplanet, mass=volume, "
                            "energy=max(heat, salt) content drift, grid-space synthesis"))



# ---------------------------------------------------------------------------
# Registry of probes (name -> function); the gate's budgets.json is keyed
# by these names.
# ---------------------------------------------------------------------------

PROBES: dict[str, Callable[[], ProbeResult]] = {
    "sw_spectral": probe_sw_spectral,
    "sw_latlon": probe_sw_latlon,
    "sw_cubed_sphere": probe_sw_cubed_sphere,
    "sw_mpas": probe_sw_mpas,
    "pe_spectral": probe_pe_spectral,
    "pe_cubed_sphere": probe_pe_cubed_sphere,
    "pe_latlon": probe_pe_latlon,
    "pe_mpas": probe_pe_mpas,
    "nh_cubed_sphere": probe_nh_cubed_sphere,
    "ocean_cubed_sphere": probe_ocean_cubed_sphere,
    "ocean_latlon": probe_ocean_latlon,
    "ocean_mpas": probe_ocean_mpas,
    "nh_spectral": probe_nh_spectral,
    "nh_mpas": probe_nh_mpas,
    "sw_cdgrid": probe_sw_cdgrid,
    "sw_fv3fb": probe_sw_fv3fb,
    "sw_fv3edge": probe_sw_fv3edge,
    "ocean_spectral": probe_ocean_spectral,
    "nh_plane": probe_nh_plane,
}


def run_probe(name: str) -> ProbeResult:
    """Run one probe; an exception becomes an ``ERROR`` result (NaN drifts)."""
    t0 = time.time()
    try:
        result = PROBES[name]()
        if result.name != name:
            raise RuntimeError(f"probe {name!r} reported name {result.name!r}")
        return result
    except Exception:  # noqa: BLE001 -- reported, and fails every budget
        tb = traceback.format_exc().strip().splitlines()[-1]
        return ProbeResult(name=name, solver="?", variant="?",
                           mass_rel_max=math.nan, energy_rel_max=math.nan,
                           mass_rel_end=math.nan, energy_rel_end=math.nan,
                           n_steps=0, wall=time.time() - t0,
                           x64=bool(jax.config.jax_enable_x64),
                           status="ERROR", notes=tb[:300])
