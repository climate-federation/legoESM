"""Kinetic energy of one baroclinic Coriolis rotation.

The forward-backward rotation (u' with the old v', then v' with the new u')
adds energy of order (f dt)^2 to a zonal flow every step (Sielecki 1968),
1.2 percent per step here (20N to 32N, dt = 1800 s), which feeds zonal
geostrophic jets.  ``coriolis_time_scheme="trapezoidal"`` (Crank-Nicolson)
with ``coriolis_baroclinic_operator="energy_conserving"`` (equal and opposite
pair coefficients) leaves the energy unchanged to round-off for any flow,
also over partial cells, and still rotates the flow.  The trapezoidal scheme
with the four point average keeps a residual that does not vanish as dt -> 0
(f and the face weights differ between u and v faces).

``coriolis_time_scheme="trapezoidal_step"`` centres the rotation on the whole step,
u1 = u0 + dt T + dt C((u0 + u1)/2), with u0 the velocity before the explicit
tendency T.  Its energy change is then exactly dt times the work of T on the centred
velocity (u0 + u1)/2, so the forward pressure gradient stage no longer adds
(1/2) dt^2 |T|^2, about (f dt)^2 of the energy of balanced flow per step.
"""
import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.precision import PrecisionPolicy, set_policy  # noqa: E402
from legoesm.grids.factory import create_regional_grid  # noqa: E402
from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as oml  # noqa: E402
from legoesm.ocean.dynamics.latlon_cgrid_operators import (  # noqa: E402
    coriolis_cgrid, coriolis_pair_coefficients, coriolis_pair_u, coriolis_pair_v,
    min_cell_to_uface, min_cell_to_vface)
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel  # noqa: E402
from legoesm.ocean.init_latlon_cgrid import (  # noqa: E402
    make_partial_cell_latlon, rest_state_latlon_cgrid_ocean)
from legoesm.ocean.state import LatLonCGridOceanConfig  # noqa: E402
from legoesm.ocean.vertical import compute_layer_thickness, create_z_star_from_thicknesses  # noqa: E402

set_policy(PrecisionPolicy.fp64())
DT = 1800.0


def _setup(time_scheme, operator, flow):
    grid, wall = create_regional_grid("latlon", n_lat=12, n_lon=16, lat_south=20.0,
                                      lat_north=32.0, lon_west=140.0, lon_east=156.0)
    ocean = np.asarray(wall) > 0.5
    dz = np.full(6, 500.0)
    zc = create_z_star_from_thicknesses(dz)
    if flow == "zonal":                                   # flat bottom, full cells
        zc_pc, H, lm = zc, np.where(ocean, 3000.0, 0.0), ocean.astype(float)
    else:                                                 # a ridge of partial cells
        lon = np.broadcast_to(np.linspace(139.5, 156.5, 18)[None, :], (14, 18))
        H = np.where(ocean, 3000.0 - 1700.0 * np.exp(-((lon - 148.0) / 2.0) ** 2), 0.0)
        zc_pc, H, lm = make_partial_cell_latlon(zc, H, ocean.astype(float))
    cfg = LatLonCGridOceanConfig.from_flat(coriolis_time_scheme=time_scheme,
                                           coriolis_baroclinic_operator=operator)
    model = LatLonCGridOceanModel(grid, zc_pc, cfg)
    st = rest_state_latlon_cgrid_ocean(grid, zc_pc, land_mask_override=jnp.asarray(lm, dtype=jnp.float64),
                                       H_bathy_override=jnp.asarray(H, dtype=jnp.float64),
                                       H_max=float(zc.H_max))
    h = compute_layer_thickness(st.eta.data, st.H_bathy.data, zc_pc)
    hu = np.asarray(min_cell_to_uface(h)) * np.asarray(st.u_mask.data)[..., None]
    hv = np.asarray(min_cell_to_vface(h, model.grid)) * np.asarray(st.v_mask.data)[..., None]
    if flow == "zonal":
        zmid = np.cumsum(dz) - dz / 2
        u0 = 0.5 * np.cos(np.pi * zmid / 3000.0)[None, None, :] * (hu > 0)
        v0 = np.zeros(hv.shape)
    else:                                                 # any flow: random u and v
        rng = np.random.default_rng(0)
        u0, v0 = rng.normal(0.0, 0.3, hu.shape) * (hu > 0), rng.normal(0.0, 0.3, hv.shape) * (hv > 0)
    # zero depth mean, so the output is the rotated perturbation itself
    u0 = u0 - ((u0 * hu).sum(-1) / np.maximum(hu.sum(-1), 1e-10))[..., None] * (hu > 0)
    v0 = v0 - ((v0 * hv).sum(-1) / np.maximum(hv.sum(-1), 1e-10))[..., None] * (hv > 0)
    u0[:, -1] = u0[:, 0]                                  # periodic duplicate u face, as the model
    Au = (np.asarray(model.grid.dx_u) * np.asarray(model.grid.dy_u))[..., None]
    Av = (np.asarray(model.grid.dx_v) * np.asarray(model.grid.dy_v))[..., None]
    nx = Au.shape[1] - 1                                  # count the duplicate u face once

    def rot(u, v, **kw):
        return oml._forward_backward_coriolis_3d(jnp.asarray(u), jnp.asarray(v), DT, model.grid, model.z_coord,
                                                 model.config, st.u_mask.data, st.v_mask.data, st.land_mask.data,
                                                 st.eta.data, st.H_bathy.data, **kw)

    def dot(a, b, c, d):                                  # sum of h A (a c + b d) over faces
        return float(np.sum((hu * Au * np.asarray(a) * np.asarray(c))[:, :nx])
                     + np.sum(hv * Av * np.asarray(b) * np.asarray(d)))

    def zero_mean(u, v):
        u = u - ((u * hu).sum(-1) / np.maximum(hu.sum(-1), 1e-10))[..., None] * (hu > 0)
        v = v - ((v * hv).sum(-1) / np.maximum(hv.sum(-1), 1e-10))[..., None] * (hv > 0)
        u[:, -1] = u[:, 0]
        return u, v

    return model, st, u0, v0, hu, hv, rot, dot, zero_mean


def _ke_change(time_scheme, operator="four_point", flow="zonal"):
    _, _, u0, v0, _, _, rot, dot, _ = _setup(time_scheme, operator, flow)
    u1, v1 = rot(u0, v0)
    return (dot(u1, v1, u1, v1) - dot(u0, v0, u0, v0)) / dot(u0, v0, u0, v0), float(np.abs(np.asarray(v1) - v0).max())


def test_forward_backward_adds_energy_to_zonal_flow():
    dke, dv = _ke_change("forward_backward")
    assert dke > 4e-3, dke                    # measured 1.2e-2
    assert dv > 0.03, dv


def test_trapezoidal_energy_conserving_is_neutral_to_round_off_for_any_flow():
    for flow in ("zonal", "random_partial_cells"):
        dke, dv = _ke_change("trapezoidal", "energy_conserving", flow)
        assert abs(dke) < 1e-13, (flow, dke)
        assert dv > 0.03, (flow, dv)          # dt f u is about 0.06 m/s: the flow still turns


def test_trapezoidal_four_point_keeps_a_spatial_residual():
    dke, _ = _ke_change("trapezoidal", "four_point", "random_partial_cells")
    assert abs(dke) > 1e-9, dke


def _pair(grid, hu, hv, **kw):
    pre = coriolis_pair_coefficients(grid, hu, hv, jnp.float64, **kw)
    return lambda v: coriolis_pair_u(pre, v), lambda u: coriolis_pair_v(pre, u, grid)


@pytest.mark.parametrize("layout", ["sphere", "fold, duplicate row", "fold, pivot row"])
@pytest.mark.parametrize("depth_sum", [False, True])
def test_pair_operator_does_no_work_on_the_sphere_and_across_the_fold(layout, depth_sum):
    """Random flow, land and partial cells, equator included: net work over the
    absolute work.  The four-point average does 1e-2 (fold: 2e-4 to 4e-3)."""
    from legoesm.grids.latlon import create_latlon_geometry
    from legoesm.grids.tripole import create_synthetic_tripole, create_synthetic_tripole_pivot
    n, m, k = 20, 40, 5
    g = {"sphere": create_latlon_geometry, "fold, duplicate row": create_synthetic_tripole,
         "fold, pivot row": create_synthetic_tripole_pivot}[layout](n, m)
    rng = np.random.default_rng(1)
    h = (rng.uniform(20.0, 400.0, (n, m, k)) * (rng.uniform(size=(n, m, 1)) > 0.25)
         * (rng.uniform(size=(n, m, k)) > 0.1))
    u, v = rng.normal(size=(n, m + 1, k)), rng.normal(size=(n + 1, m, k))
    u[:, -1] = u[:, 0]
    a_weight, b_weight = np.ones(n), np.ones(n + 1)       # physical share of each stored row
    if layout == "fold, duplicate row":     # row n-1 is the image of row n-2, face n-1 the seam
        p, pv = np.asarray(g.fold.perm_T), np.asarray(g.fold.perm_v)

        def image(name):
            a = np.array(np.broadcast_to(np.asarray(getattr(g, name)), (n, m)))
            a[-1] = a[-2][p]
            return jnp.asarray(a)

        def copy(name):                                   # zonally uniform here
            a = np.array(np.broadcast_to(np.asarray(getattr(g, name)), (n, m + 1)))
            a[-1] = a[-2]
            return jnp.asarray(a)
        g = g._replace(f_T=image("f_T"), area_T=image("area_T"), dx_u=copy("dx_u"), dy_u=copy("dy_u"))
        h[-1], u[-1, :-1] = h[-2][p], -np.roll(u[-2, :-1], -1, axis=0)[p]
        v[-2] = 0.5 * (v[-2] - v[-2][pv])
        a_weight[-1], b_weight[-2:] = 0.0, (0.5, 0.0)
    elif layout == "fold, pivot row":       # row n-1 is its own image
        p, pv = np.asarray(g.fold.perm_T), np.asarray(g.fold.perm_v)
        h[-1] = 0.5 * (h[-1] + h[-1][p])
        u[-1, :-1] = 0.5 * (u[-1, :-1] - np.roll(u[-1, :-1], -1, axis=0)[p])
        v[-1] = -v[-2][pv]
        a_weight[-1], b_weight[-1] = 0.5, 0.0
    u[:, -1] = u[:, 0]
    hu = np.asarray(min_cell_to_uface(jnp.asarray(h)))
    hv = np.asarray(min_cell_to_vface(jnp.asarray(h), g))
    if depth_sum:
        u, v = u[..., 0] * (hu.sum(-1) > 0), v[..., 0] * (hv.sum(-1) > 0)
    else:
        u, v = u * (hu > 0), v * (hv > 0)
    u, v = jnp.asarray(u), jnp.asarray(v)
    cor_u, cor_v = _pair(g, jnp.asarray(hu), jnp.asarray(hv), depth_sum=depth_sum)
    au, av = np.asarray(g.dx_u * g.dy_u), np.asarray(g.dx_v * g.dy_v)

    def net_work(cu, cv):
        wu, wv = (hu.sum(-1), hv.sum(-1)) if depth_sum else (hu, hv)
        a = np.einsum("j,ji...->ji...", a_weight, au[(...,) + (None,) * (u.ndim - 2)] * wu * np.asarray(u * cu))[:, :m]
        b = np.einsum("j,ji...->ji...", b_weight, av[(...,) + (None,) * (u.ndim - 2)] * wv * np.asarray(v * cv))
        return (a.sum() + b.sum()) / (np.abs(a).sum() + np.abs(b).sum())
    assert abs(net_work(cor_u(v), cor_v(u))) < 1e-15
    if not depth_sum:
        assert abs(net_work(*coriolis_cgrid(u, v, g))) > 1e-4      # the check is not vacuous


@pytest.mark.parametrize("solver", ["explicit_substep", "implicit_cn"])
def test_front_across_the_equator_does_not_run_away(solver):
    """8 K front across the equator, inviscid, defaults: after 4 days the energy
    is conserved to 8 % of the kinetic energy (loss: the momentum transport
    dissipates) and the flow stays below 1 m/s.  With the four-point averages
    it reached 3.9 m/s having released 0.3 % of its kinetic energy."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    from legoesm.ocean.vertical import create_ocean_z_star

    def run(**kw):
        grid, zc = create_latlon_grid(8, 16), create_ocean_z_star(n_levels=4, H_max=4000.0)
        c = LatLonCGridOceanConfig.from_flat(
            A_h=0.0, K_v=0.0, A_v=0.0, bottom_drag_r=0.0, eos="linear", n_barotropic_substeps=8,
            tracer_advection="centered", barotropic_solver=solver, **kw)
        model = LatLonCGridOceanModel(grid, zc, c)
        s = rest_state_latlon_cgrid_ocean(grid, zc, H_max=4000.0, land_lat_threshold=80.0)
        s = s._replace(T=s.T.replace(data=s.T.data + 4.0 * jnp.tanh(
            jnp.degrees(model.grid.lat) / 15.0)[:, None, None]))

        def energy(x):
            return compute_boussinesq_total_energy(
                x, zc, grid_type="latlon", grid=model.grid, eos_fn=make_eos_fn(c.eos, c.eos_linear),
                rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
        e0 = energy(s)
        s, _ = model.integrate_scan(s, n_steps=192, dt=DT)
        e1 = energy(s)
        return (e1.total - e0.total) / e1.KE, float(jnp.max(jnp.abs(s.u.data)))
    created, umax = run()
    assert -0.08 < created < 0.01 and umax < 1.0, (created, umax)
    created, umax = run(coriolis_baroclinic_operator="four_point", barotropic_coriolis="avg")
    assert created > 0.9 and umax > 3.0, (created, umax)


def test_unknown_coriolis_options_raise():
    grid, _ = create_regional_grid("latlon", n_lat=4, n_lon=4, lat_south=20.0, lat_north=24.0,
                                   lon_west=140.0, lon_east=144.0)
    zc = create_z_star_from_thicknesses(np.full(2, 500.0))
    for field, value in (("coriolis_time_scheme", "leapfrog"), ("coriolis_baroclinic_operator", "een")):
        with pytest.raises(ValueError):
            LatLonCGridOceanModel(grid, zc, LatLonCGridOceanConfig.from_flat(**{field: value}))


def test_step_centred_energy_change_is_the_work_on_the_centred_velocity():
    """Any flow, any tendency, partial cells: KE(u1) - KE(u0) = 2 dt (T, (u0 + u1)/2) to round-off."""
    for operator in ("energy_conserving",):
        _, _, u0, v0, hu, hv, rot, dot, zero_mean = _setup("trapezoidal_step", operator, "random_partial_cells")
        rng = np.random.default_rng(1)
        Tu, Tv = zero_mean(rng.normal(0.0, 2e-5, hu.shape) * (hu > 0), rng.normal(0.0, 2e-5, hv.shape) * (hv > 0))
        u1, v1 = (np.asarray(x) for x in rot(u0 + DT * Tu, v0 + DT * Tv, u_old=jnp.asarray(u0), v_old=jnp.asarray(v0)))
        dke = dot(u1, v1, u1, v1) - dot(u0, v0, u0, v0)
        work = 2.0 * DT * dot(Tu, Tv, 0.5 * (u0 + u1), 0.5 * (v0 + v1))
        assert abs(dke - work) < 1e-12 * dot(u0, v0, u0, v0), (dke, work)
        assert abs(work) > 1e-6 * dot(u0, v0, u0, v0)    # the tendency does work: the check is not vacuous


def test_step_centred_removes_the_gain_of_a_balanced_forward_stage():
    """T balancing the Coriolis force of u0 (geostrophy): the step-centred rotation keeps the energy, the
    rotation of the forward-stage velocity gains about (f dt)^2 of it."""
    model, st, u0, v0, hu, hv, rot, dot, zero_mean = _setup("trapezoidal_step", "energy_conserving", "zonal")
    cor_u, cor_v = _pair(model.grid, jnp.asarray(hu), jnp.asarray(hv))
    # the Coriolis acceleration is (cor_u(v), cor_v(u)) (the rotation adds dt cor_u(v') to u' and subtracts
    # dv = -dt cor_v(u') from v'); T is minus that
    Tu, Tv = zero_mean(-np.asarray(cor_u(jnp.asarray(v0))) * (hu > 0), -np.asarray(cor_v(jnp.asarray(u0))) * (hv > 0))
    E0 = dot(u0, v0, u0, v0)
    us, vs = u0 + DT * Tu, v0 + DT * Tv
    u1, v1 = rot(us, vs, u_old=jnp.asarray(u0), v_old=jnp.asarray(v0))
    gain_centred = (dot(u1, v1, u1, v1) - E0) / E0
    _, _, _, _, _, _, rot_trap, _, _ = _setup("trapezoidal", "energy_conserving", "zonal")
    u2, v2 = rot_trap(us, vs)
    gain_trap = (dot(u2, v2, u2, v2) - E0) / E0
    assert gain_trap > 4e-3, gain_trap                   # about (f dt)^2 at 20N to 32N
    assert abs(gain_centred) < 1e-2 * gain_trap, (gain_centred, gain_trap)


def test_step_centred_needs_the_old_velocity():
    _, _, u0, v0, _, _, rot, _, _ = _setup("trapezoidal_step", "energy_conserving", "zonal")
    with pytest.raises(ValueError):
        rot(u0, v0)


def _balanced_step(time_scheme, flow):
    """One step from a flow whose Coriolis force the explicit tendency T cancels exactly; returns the
    largest velocity change over the largest velocity."""
    _, _, u0, _, _, hv, rot, _, _ = _setup("forward_backward", "four_point", "zonal")
    prof = u0[6, 8]                                       # depth profile with zero mean
    v0 = np.zeros(hv.shape)
    if flow == "meridional":                              # balanced by an east-west T
        u0, v0 = np.zeros(u0.shape), prof[None, None, :] * (hv > 0)
        # the forward half adds dt f avg(v0) to u: that increment is -dt T
        u_rot = np.asarray(rot(u0, v0)[0])
        us, vs = u0 - (u_rot - u0), v0
    else:                                                 # balanced by a north-south T
        v_rot = np.asarray(rot(u0, v0)[1])
        us, vs = u0, v0 - (v_rot - v0)
    _, _, _, _, _, _, step, _, _ = _setup(time_scheme, "four_point", "zonal")
    old = dict(u_old=jnp.asarray(u0), v_old=jnp.asarray(v0)) if time_scheme == "trapezoidal_step" else {}
    u1, v1 = step(us, vs, **old)
    return max(np.abs(np.asarray(u1) - u0).max(), np.abs(np.asarray(v1) - v0).max()) / np.abs(prof).max()


def test_default_scheme_keeps_balanced_flow_unchanged_in_both_directions():
    """Geostrophic flow is a fixed point of the default step, for a north-south and an east-west tendency."""
    default = LatLonCGridOceanConfig.from_flat().coriolis_time_scheme
    assert default == "trapezoidal_step"
    for flow in ("zonal", "meridional"):
        assert _balanced_step(default, flow) < 1e-11, flow


def test_forward_backward_accelerates_balanced_zonal_flow_only():
    """The reason for the default: a balanced zonal flow gains (f dt)^2 per step, a meridional one nothing."""
    f_dt = 2 * constants.Omega * np.sin(np.deg2rad(20.0)) * DT      # smallest f dt on this grid
    assert _balanced_step("forward_backward", "zonal") > 0.5 * f_dt ** 2
    assert _balanced_step("forward_backward", "meridional") < 1e-11


def test_long_steps_warn_and_then_raise(recwarn):
    f = 2 * constants.Omega                                          # the pole
    oml.check_trapezoidal_coriolis_dt(f, 3600.0)
    assert not recwarn.list
    with pytest.warns(UserWarning, match="no longer solved to round-off"):
        oml.check_trapezoidal_coriolis_dt(f, 7200.0)
    with pytest.raises(ValueError, match="diverges"):
        oml.check_trapezoidal_coriolis_dt(f, 14400.0)


@pytest.mark.parametrize("entry", ["step", "segment", "serial segment"])
def test_the_sharded_entries_refuse_a_diverging_rotation(entry):
    """They trace the time step, so the check must run before that."""
    from legoesm.ocean.dynamics.sharded_ocean_step import make_sharded_ocean_segment, make_sharded_ocean_step
    model, st, *_ = _setup("trapezoidal_step", "four_point", "zonal")
    model._ensure_vertex_mask(st)
    mesh = None if entry == "serial segment" else jax.sharding.Mesh(np.array(jax.devices()[:1]), ("lat",))
    run = make_sharded_ocean_step(model, mesh) if entry == "step" else make_sharded_ocean_segment(model, mesh, 2)
    with pytest.raises(ValueError, match="diverges"):
        run(st, 30000.0)


def test_the_model_step_refuses_a_diverging_rotation():
    model, st, *_ = _setup("trapezoidal_step", "four_point", "zonal")
    with pytest.raises(ValueError, match="diverges"):
        model.step(st, 30000.0)
