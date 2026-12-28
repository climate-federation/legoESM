"""As energy_probe.py, with a smooth flow instead of noise: a surface jet along the equator above water that spreads polewards (upwelling), return flow below.
Every legitimate advective term is odd in the velocity and must cancel in the total; upwind mixing is even.  (E(u) - E(-u)) / 2 is what advection creates."""
import itertools, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from legoesm.core.precision import PrecisionPolicy, set_policy
set_policy(PrecisionPolicy.fp64())
sys.path.insert(0, "tests/ocean/unit")
import test_ocean_pe_generic as G
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as ll, ocean_pe_mpas as mp
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star

z = create_ocean_z_star(n_levels=5, H_max=4000.0, dz_surface=50.0, dz_deep=1500.0); dz = np.asarray(z.dz_ref); w = dz / dz.sum(); L = np.deg2rad(60.0)
prof = np.array([1.0, 0.6, 0.0, -0.5, -0.2]); no_mean = lambda q: q - (q @ w)[..., None]
jet = lambda lon, lat: 1.0 * np.cos(0.5 * np.pi * np.clip(lat / L, -1, 1)) ** 4 * (1.0 + 0.2 * np.sin(2 * lon)); out = lambda lon, lat: 0.2 * np.sin(np.pi * np.clip(lat / L, -1, 1))


def latlon(n, sign, **kw):
    grid = create_latlon_grid(n_lat=n, n_lon=2 * n); s, _ = G._latlon_state(grid, z); lat = np.asarray(grid.lat); d = np.pi / n; latv = np.arange(n + 1) * d - np.pi / 2; lu, lv = np.arange(2 * n + 1) * d, (np.arange(2 * n) + .5) * d
    um, vm = np.asarray(s.u_mask.data)[..., None], np.asarray(s.v_mask.data)[..., None]; u = sign * no_mean(jet(lu[None, :], lat[:, None])[..., None] * prof) * um; v = sign * no_mean(out(lv[None, :], latv[:, None])[..., None] * prof) * vm
    s = s._replace(u=s.u.replace(data=jnp.asarray(u)), v=s.v.replace(data=jnp.asarray(v)), T=s.T.replace(data=jnp.full_like(s.T.data, 10.)), S=s.S.replace(data=jnp.full_like(s.S.data, 35.)), eta=s.eta.replace(data=jnp.zeros_like(s.eta.data)))
    t = ll.latlon_cgrid_ocean_baroclinic_tendencies(s, grid, z, LatLonCGridOceanConfig.from_flat(A_h=0., B_h=0., C_smag_lap=0., bottom_drag_r=0., **kw), dt=300.); au, av = np.cos(lat)[:, None, None], np.cos(latv)[:, None, None]; du, dv = np.asarray(t.du_dt.data), np.asarray(t.dv_dt.data)
    return (au * dz * u * du)[:, :-1].sum() + (av * dz * v * dv).sum(), (au * dz * abs(u * du))[:, :-1].sum() + (av * dz * abs(v * dv)).sum()


def mpas(level, sign, **kw):
    mesh = create_voronoi_mesh(subdivision_level=level); s = G._mpas_state(mesh, z); m = np.asarray(s.land_mask.data); c = np.asarray(mesh.cellsOnEdge); em = (m[c[0]] * m[c[1]])[:, None]; a = (np.asarray(mesh.dcEdge) * np.asarray(mesh.dvEdge))[:, None]; lon, lat, ang = (np.asarray(getattr(mesh, k)) for k in ("lonEdge", "latEdge", "angleEdge"))
    u = sign * no_mean((jet(lon, lat) * np.cos(ang) + out(lon, lat) * np.sin(ang))[:, None] * prof) * em
    s = s._replace(u=s.u.replace(data=jnp.asarray(u)), T=s.T.replace(data=jnp.full_like(s.T.data, 10.)), S=s.S.replace(data=jnp.full_like(s.S.data, 35.)), eta=s.eta.replace(data=jnp.zeros_like(s.eta.data)))
    t = mp.mpas_ocean_baroclinic_tendencies(s, mesh, z, MPASOceanConfig(A_h=0., bottom_drag_r=0., K_zeta_bih=0., **kw)); du = np.asarray(t.du_dt.data) + np.asarray(t.F_slow_u.data)[:, None]
    return (a * dz * u * du).sum(), (a * dz * abs(u * du)).sum()


d = MPASOceanConfig(); print("MPAS defaults", {k: getattr(d, k) for k in d._fields if any(q in k.lower() for q in ("ke_", "pv", "apvm", "vort", "kinetic", "a_h", "b_h", "zeta", "visc"))})
for kind, sizes, schemes, kes in (("latlon", (12, 24, 48), ("upwind_perturbation", "upwind_advective"), ("centered", "c2")), ("mpas", (2, 3, 4, 5), ("upwind_perturbation", "upwind_advective", "nemo_advective"), (None,))):
    for n, vs, ke in itertools.product(sizes, schemes, kes):
        kw = dict(vertical_momentum_scheme=vs) | ({} if ke is None else dict(ke_gradient_scheme=ke)); f = latlon if kind == "latlon" else mpas
        (p, g), (m, _) = f(n, 1, **kw), f(n, -1, **kw); print(f"{kind} {n} {vs:20s} {str(ke):9s} created (odd part) {(p - m) / 2 / g:+.2e}  mixing (even part) {(p + m) / 2 / g:+.2e}  of the gross work", flush=True)
print("UNIT_DONE energy")
