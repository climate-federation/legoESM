"""Track 1 tests: Sharded & End-to-End Differentiable Coupled ESM.

Verifies:
1. ``slice_regrid_weights_dst_rows`` + ``remap_field_sharded`` bit-identity,
   destination-band ``P(..., 'lat', None)`` placement, global flux conservation,
   and ``jax.grad`` parity vs ``remap_field`` (plus non-vacuous planted control).
2. Sharded 3-D ocean coupling in ``CoupledESMDriver`` (``ocean_spmd=True``):
   sharded ``P('lat', ...)`` 3-D state residency, 2-D surface-only gather in
   ``_ocean_surface_KuvC``, multi-substep ``_step_ocean`` numerical parity
   against serial 3-D ocean coupling, and checkpoint round-trip.
3. ``integrate_coupled_functional`` (``lax.scan`` + 2-level sqrt(N) checkpointing):
   exact moist-enthalpy + slab-ocean energy conservation ``in - out - d(storage) == 0``
   to machine precision (with non-vacuous control when atmospheric tendency feedback
   is omitted), end-to-end ``jax.grad`` vs finite differences across cross-grid
   slab coupling AND 3-D C-grid ocean subcycling.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.coupler.config import CouplerConfig
from legoesm.coupler.functional_rollout import (
    CoupledFunctionalCarry,
    coupled_total_energy,
    integrate_coupled_functional,
    make_coupled_functional_step,
)
from legoesm.coupler.grid_remap import (
    build_band_regrid_weights,
    make_grid_remapper,
    remap_field,
    remap_field_sharded,
)
from legoesm.driver.coupled_config import CoupledConfig
from legoesm.driver.coupled_esm_driver import CoupledESMDriver
from legoesm.grids.conservative_regrid import (
    compute_overlap_weights,
    slice_regrid_weights_dst_rows,
)
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import (
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.simple_ocean import SimpleOceanConfig, init_slab_state
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ocean.vertical import create_ocean_z_star


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev = get_policy()
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


class TestDestinationBandShardedRegrid:
    def test_slice_and_sharded_remap_bit_identical_and_conservative(self):
        src_lat = np.linspace(-np.pi / 2, np.pi / 2, 13)
        src_lon = np.linspace(0.0, 2.0 * np.pi, 25)
        dst_lat = np.linspace(-np.pi / 2, np.pi / 2, 9)
        dst_lon = np.linspace(0.0, 2.0 * np.pi, 17)

        weights = compute_overlap_weights(src_lat, src_lon, dst_lat, dst_lon)
        bands = build_band_regrid_weights(weights, 4)
        assert bands is not None and len(bands) == 4

        rng = np.random.default_rng(42)
        src_field = jnp.asarray(100.0 + 25.0 * rng.standard_normal((12, 24)))
        global_out = remap_field(src_field, weights)

        # Concatenating per-band row slices is IEEE-754 bit-identical
        cat_out = jnp.concatenate(
            [remap_field(src_field, bw) for bw in bands], axis=0,
        )
        np.testing.assert_array_equal(np.asarray(cat_out), np.asarray(global_out))

        # Conservation: spherical integral matches source to machine precision
        src_area = (np.sin(src_lat[1:]) - np.sin(src_lat[:-1]))[:, None] * np.diff(src_lon)[None, :]
        dst_area = (np.sin(dst_lat[1:]) - np.sin(dst_lat[:-1]))[:, None] * np.diff(dst_lon)[None, :]
        int_src = float(jnp.sum(src_field * jnp.asarray(src_area)))
        int_dst = float(jnp.sum(cat_out * jnp.asarray(dst_area)))
        assert abs(int_src - int_dst) / abs(int_src) < 1e-14

        # Non-vacuous control: dropping one band breaks the global integral
        broken_dst = float(jnp.sum(cat_out[:6] * jnp.asarray(dst_area[:6])))
        assert abs(int_src - broken_dst) / abs(int_src) > 0.1

        devs = jax.devices()
        n_use = 4 if len(devs) >= 4 else (2 if len(devs) >= 2 else 1)
        mesh = Mesh(np.array(devs[:n_use]), ("lat",))
        src_sharded = jax.device_put(src_field, NamedSharding(mesh, P("lat", None)))
        sharded_out = remap_field_sharded(src_sharded, weights, mesh)
        assert sharded_out.shape == (8, 16)
        if n_use > 1:
            assert sharded_out.sharding.spec == P("lat", None)
        np.testing.assert_array_equal(np.asarray(sharded_out), np.asarray(global_out))

        # 3-D leading-axis vmap + reverse-mode jax.grad bit-identity
        src_3d = jnp.asarray(rng.standard_normal((3, 12, 24)))
        src_3d_sh = jax.device_put(src_3d, NamedSharding(mesh, P(None, "lat", None)))
        out_3d_sh = remap_field_sharded(src_3d_sh, weights, mesh)
        out_3d_ref = remap_field(src_3d, weights)
        np.testing.assert_allclose(np.asarray(out_3d_sh), np.asarray(out_3d_ref), rtol=0, atol=1e-15)

        w_loss = jnp.asarray(rng.standard_normal((8, 16)))
        w_loss_sh = jax.device_put(w_loss, NamedSharding(mesh, P("lat", None)))
        g_ref = jax.grad(lambda x: jnp.sum(remap_field(x, weights) * w_loss))(src_field)
        g_sh = jax.grad(lambda x: jnp.sum(remap_field_sharded(x, weights, mesh) * w_loss_sh))(src_sharded)
        np.testing.assert_allclose(np.asarray(g_sh), np.asarray(g_ref), rtol=1e-14, atol=1e-14)


GRID_N_LAT, GRID_N_LON, NLEV = 8, 16, 4


def _flat_ocean_config(**overrides):
    base = dict(
        barotropic_solver="explicit_substep",
        n_barotropic_substeps=4,
        momentum_time_integrator="rk3",
        barotropic_slow_forcing_depth_evaluation="min_rule_live",
        pgf_scheme="smc03",
        implicit_vertical_mixing=True,
        A_h=1.0e4,
    )
    base.update(overrides)
    return LatLonCGridOceanConfig.from_flat(**base)


def _make_stub_driver(tmp_path, ocfg, *, ocean_spmd: bool):
    """A CoupledESMDriver stand-in carrying only the 3-D ocean pieces."""
    grid = create_latlon_grid(n_lat=GRID_N_LAT, n_lon=GRID_N_LON)
    z = create_ocean_z_star(n_levels=NLEV, H_max=4000.0)
    H_bathy, land_mask = idealized_bathymetry_latlon_cgrid(
        grid, H_max=4000.0, land_lat_threshold=90.0,
    )
    st0 = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=18.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=land_mask, H_bathy_override=H_bathy,
    )
    # Add smooth initial u/v/T structure so surface extraction & halos are exercised
    lat2d = jnp.asarray(grid.grid_lat)
    lon2d = jnp.asarray(grid.grid_lon)
    dT = 2.0 * jnp.cos(lat2d)[..., None] * jnp.sin(lon2d)[..., None] * jnp.linspace(1.0, 0.2, 4)
    u_init = 0.15 * jnp.cos(lat2d[:, :1, None]) * jnp.ones((8, 17, 4))
    v_init = jnp.zeros((9, 16, 4)).at[1:-1].set(0.08)
    st0 = st0._replace(
        T=st0.T.replace(data=st0.T.data + dT),
        u=st0.u.replace(data=u_init * st0.u_mask.data[..., None]),
        v=st0.v.replace(data=v_init * st0.v_mask.data[..., None]),
    )
    om = LatLonCGridOceanModel(grid, z, ocfg)
    ccfg = CoupledConfig(
        ocean_mode="dynamic",
        ocean_config=ocfg,
        ocean_nlev=4,
        ocean_dt_s=150.0,
        coupling_dt=300.0,
        f_land_mode="zero",
        ocean_spmd=ocean_spmd,
    )
    drv = SimpleNamespace(
        coupled_cfg=ccfg,
        _ocean_grid=grid,
        _ocean_model=om,
        _ocean_step=om.step,
        _ocean_z_coord=z,
        _ocean_land_mask=land_mask,
        _ocean_state=st0,
        _ocean_T_target=None,
        _ocean_S_target=None,
        _ocean_is_mpas=False,
        _is_dynamic_ocean=True,
        _ocean_spmd_mesh=None,
        _sharded_ocean_step=None,
        _coupler_cfg=CouplerConfig(),
        _grid_remapper=make_grid_remapper(grid, grid),
        _tile_config=SimpleNamespace(
            f_land=jnp.zeros((8, 16)),
            f_lake=jnp.zeros((8, 16)),
        ),
        _sfc_state=None,
        _last_sfc_response=None,
        _dry_to_wet_dst=None,
        _CKPT_VERSION=CoupledESMDriver._CKPT_VERSION,
        _owned_to_ocean=None,
        _sfc_flux_handback=None,
        _sst_mean_init=291.15,
        output_dir=tmp_path,
    )
    drv._ocean_surface_KuvC = CoupledESMDriver._ocean_surface_KuvC.__get__(drv)
    drv._assemble_ocean_forcing = CoupledESMDriver._assemble_ocean_forcing.__get__(drv)
    drv._add_water_heat = CoupledESMDriver._add_water_heat.__get__(drv)
    drv._apply_ocean_restoring = CoupledESMDriver._apply_ocean_restoring.__get__(drv)
    drv._ocean_ice_concentration = CoupledESMDriver._ocean_ice_concentration.__get__(drv)
    drv._slab_open_water_frac = CoupledESMDriver._slab_open_water_frac.__get__(drv)
    drv._maybe_init_ocean_spmd = CoupledESMDriver._maybe_init_ocean_spmd.__get__(drv)
    drv._step_ocean = CoupledESMDriver._step_ocean.__get__(drv)
    drv._ice_freeze_scheme = CoupledESMDriver._ice_freeze_scheme.__get__(drv)
    drv.coupled_checkpoint_arrays = CoupledESMDriver.coupled_checkpoint_arrays.__get__(drv)
    drv.load_coupled_checkpoint = CoupledESMDriver.load_coupled_checkpoint.__get__(drv)
    drv._maybe_init_ocean_spmd()
    return drv


def _atm_forcing():
    from legoesm.core.coupling_fields import AtmToSurface

    ones = jnp.ones((8, 16))
    atm_forcing = AtmToSurface(
        sw_down=220.0 * ones,
        lw_down=340.0 * ones,
        precip_total=2.0e-5 * ones,
        precip_snow=jnp.zeros_like(ones),
        T_lowest=293.0 * ones,
        q_lowest=0.010 * ones,
        u_lowest=5.0 * ones,
        v_lowest=-2.0 * ones,
        p_lowest=99000.0 * ones,
        p_surface=101325.0 * ones,
        rho_lowest=1.2 * ones,
        cos_zenith=0.6 * ones,
        co2_ppmv=400.0 * ones,
        has_radiation=ones,
        has_precipitation=ones,
        z_lowest=30.0 * ones,
    )
    return atm_forcing


class TestCoupledDriverSharded3DOcean:
    def test_sharded_3d_ocean_matches_serial_and_gathers_only_surface(self, tmp_path):
        devs = jax.devices()
        if len(devs) < 2:
            pytest.skip("requires >= 2 JAX devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")

        ocfg = _flat_ocean_config()
        drv_serial = _make_stub_driver(tmp_path, ocfg, ocean_spmd=False)
        drv_spmd = _make_stub_driver(tmp_path, ocfg, ocean_spmd=True)

        assert drv_spmd._ocean_spmd_mesh is not None
        assert drv_spmd._ocean_state.T.data.sharding.spec == P("lat", None, None)
        # v carrier drops top pole wall row while sharded (8 rows instead of 9)
        assert drv_spmd._ocean_state.v.data.shape == (8, 16, 4)

        sst_ref, u_ref, v_ref = drv_serial._ocean_surface_KuvC()
        sst_sh, u_sh, v_sh = drv_spmd._ocean_surface_KuvC()
        np.testing.assert_allclose(np.asarray(sst_sh), np.asarray(sst_ref), rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.asarray(u_sh), np.asarray(u_ref), rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.asarray(v_sh), np.asarray(v_ref), rtol=0, atol=1e-14)

        atm_forcing = _atm_forcing()

        # Advance 2 coupled windows x 2 ocean substeps each
        for _ in range(2):
            drv_serial._step_ocean(atm_forcing, 300.0)
            drv_spmd._step_ocean(atm_forcing, 300.0)

        gathered = CoupledESMDriver.ocean_state.fget(drv_spmd)
        assert gathered.v.data.shape == (9, 16, 4)
        np.testing.assert_allclose(
            np.asarray(gathered.T.data), np.asarray(drv_serial._ocean_state.T.data),
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(gathered.eta.data), np.asarray(drv_serial._ocean_state.eta.data),
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(gathered.u.data), np.asarray(drv_serial._ocean_state.u.data),
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(gathered.v.data), np.asarray(drv_serial._ocean_state.v.data),
            rtol=1e-12, atol=1e-12,
        )

        # Checkpoint round trip: save, advance one more window, reload -> the
        # gathered state is the SAVED one (not the advanced one), the carrier
        # is re-sharded, and the next window matches the serial driver.
        saved = jax.tree.map(np.asarray, CoupledESMDriver.ocean_state.fget(drv_spmd))
        np.savez(tmp_path / "coupled_day_0001.npz", **drv_spmd.coupled_checkpoint_arrays())
        drv_spmd._step_ocean(atm_forcing, 300.0)
        advanced = CoupledESMDriver.ocean_state.fget(drv_spmd)
        assert float(np.abs(np.asarray(advanced.T.data) - saved.T.data).max()) > 0.0
        drv_spmd.load_coupled_checkpoint(1.0, tmp_path)
        assert drv_spmd._ocean_state.T.data.sharding.spec == P("lat", None, None)
        assert drv_spmd._ocean_state.v.data.shape == (8, 16, 4)
        restored = CoupledESMDriver.ocean_state.fget(drv_spmd)
        for name in ("T", "S", "u", "v", "eta"):
            np.testing.assert_array_equal(
                np.asarray(getattr(restored, name).data), getattr(saved, name).data)
        drv_serial._step_ocean(atm_forcing, 300.0)
        drv_spmd._step_ocean(atm_forcing, 300.0)
        cont = CoupledESMDriver.ocean_state.fget(drv_spmd)
        for name in ("T", "eta", "u", "v"):
            np.testing.assert_allclose(
                np.asarray(getattr(cont, name).data),
                np.asarray(getattr(drv_serial._ocean_state, name).data),
                rtol=1e-12, atol=1e-12)


    def test_multi_substep_serial_path_runs_the_model_step_for_ab2(self, tmp_path):
        """With several ocean substeps per window the driver's batched
        ``_step_impl`` fast path is forward-Euler only; an AB2 config must take
        ``model.step`` (what the sharded step mirrors) instead."""
        ocfg = _flat_ocean_config(momentum_time_integrator="euler",
                                  outer_integrator="ab2")
        drv = _make_stub_driver(tmp_path, ocfg, ocean_spmd=False)
        sf, fw = drv._assemble_ocean_forcing(_atm_forcing())
        ref = drv._ocean_state
        for _ in range(2):
            ref = drv._ocean_model.step(ref, 150.0, freshwater=fw, surface_forcing=sf)
        drv._step_ocean(_atm_forcing(), 300.0)
        for name in ("T", "u", "v", "eta"):
            np.testing.assert_allclose(
                np.asarray(getattr(drv._ocean_state, name).data),
                np.asarray(getattr(ref, name).data), rtol=1e-12, atol=1e-12)


class TestOceanSpmdRefusesWhatItCannotShard:
    """``ocean_spmd=True`` never falls back to an unsharded ocean silently."""

    def test_indivisible_latitudes_raise(self):
        # 1 device -> "one device" refusal; >1 devices -> 7 rows never divide.
        drv = SimpleNamespace(coupled_cfg=CoupledConfig(ocean_spmd=True),
                              _ocean_grid=SimpleNamespace(n_lat=7))
        with pytest.raises(ValueError, match="ocean_spmd=True needs more than one"):
            CoupledESMDriver._maybe_init_ocean_spmd(drv)

    def test_off_is_a_no_op(self):
        drv = SimpleNamespace(coupled_cfg=CoupledConfig(ocean_spmd=False),
                              _ocean_grid=SimpleNamespace(n_lat=7))
        assert CoupledESMDriver._maybe_init_ocean_spmd(drv) is None

    def test_non_dynamic_ocean_raises(self):
        drv = SimpleNamespace(coupled_cfg=CoupledConfig(ocean_spmd=True, ocean_mode="slab"))
        with pytest.raises(ValueError, match="dynamic ocean only"):
            CoupledESMDriver._init_ocean(drv)

    def test_mpas_ocean_raises(self):
        from legoesm.grids.voronoi import create_voronoi_mesh
        drv = SimpleNamespace(coupled_cfg=CoupledConfig(ocean_spmd=True, ocean_mode="dynamic"),
                              _ocean_grid=create_voronoi_mesh(2))
        with pytest.raises(ValueError, match="not the MPAS ocean"):
            CoupledESMDriver._init_dynamic_ocean(drv, 290.0)

    @pytest.mark.parametrize("oi", ["ab2", "leapfrog"])
    def test_non_forward_euler_raises(self, oi):
        if len(jax.devices()) < 2:
            pytest.skip("requires >= 2 JAX devices")
        n = len(jax.devices())
        drv = SimpleNamespace(
            coupled_cfg=CoupledConfig(ocean_spmd=True),
            _ocean_grid=SimpleNamespace(n_lat=2 * n),
            _ocean_model=SimpleNamespace(
                config=SimpleNamespace(
                outer_integrator=oi,
                tidal_forcing=SimpleNamespace(enabled=False))),
        )
        with pytest.raises(ValueError, match="supports only outer_integrator='forward_euler'"):
            CoupledESMDriver._maybe_init_ocean_spmd(drv)

    def test_tides_raise(self):
        if len(jax.devices()) < 2:
            pytest.skip("requires >= 2 JAX devices")
        n = len(jax.devices())
        drv = SimpleNamespace(
            coupled_cfg=CoupledConfig(ocean_spmd=True),
            _ocean_grid=SimpleNamespace(n_lat=2 * n),
            _ocean_model=SimpleNamespace(config=SimpleNamespace(
                outer_integrator="forward_euler",
                tidal_forcing=SimpleNamespace(enabled=True))),
        )
        with pytest.raises(ValueError, match="does not support tidal_forcing"):
            CoupledESMDriver._maybe_init_ocean_spmd(drv)


class TestFunctionalDifferentiableCoupledRollout:
    def test_slab_cross_grid_energy_conservation_and_end_to_end_grad(self):
        atm_grid = create_latlon_grid(n_lat=6, n_lon=12)
        ocn_grid = create_latlon_grid(n_lat=8, n_lon=16)
        sigma = create_sigma_coordinate(n_levels=4)
        remapper = make_grid_remapper(atm_grid, ocn_grid)

        # Pure conservative relaxation atmosphere step (conserves column enthalpy when isolated)
        def _atm_step(st: HydrostaticState, dt: float) -> HydrostaticState:
            # Vertical dry-static mixing between adjacent levels (strictly enthalpy-conserving!)
            p_half = sigma.pressure_at_half(st.p_s.data)
            dp = p_half[..., 1:] - p_half[..., :-1]
            flux = 5.0 * (st.T.data[..., 1:] - st.T.data[..., :-1])  # upward diffusive heat flux [W/m2/c_pd]
            dT = jnp.zeros_like(st.T.data)
            dT = dT.at[..., :-1].add((constants.g / dp[..., :-1]) * flux * dt)
            dT = dT.at[..., 1:].add(-(constants.g / dp[..., 1:]) * flux * dt)
            return st._replace(T=st.T.replace(data=st.T.data + dT))

        atm_state = HydrostaticState(
            u=Field(jnp.full((6, 12, 4), 4.0), name="u"),
            v=Field(jnp.full((6, 12, 4), -1.5), name="v"),
            T=Field(jnp.full((6, 12, 4), 288.0), name="T"),
            p_s=Field(jnp.full((6, 12), 101000.0), name="p_s"),
            phis=Field(jnp.zeros((6, 12)), name="phis"),
        )
        slab_cfg = SimpleOceanConfig(mode="slab", h_mix=25.0, Q_flux=12.0)
        ocean_state = init_slab_state((8, 16), T_sfc_init=296.0)
        q_v0 = jnp.full((6, 12, 4), 0.008)

        step_seg = make_coupled_functional_step(
            atm_step_fn=_atm_step,
            sigma=sigma,
            atm_dt=300.0,
            n_atm_substeps=3,
            slab_ocean_config=slab_cfg,
            a2o_weights=remapper.a2o,
            o2a_weights=remapper.o2a,
            sw_down=240.0,
            lw_down=330.0,
            precip_total=1.5e-5,
        )

        c0 = CoupledFunctionalCarry(
            atm_state=atm_state, ocean_state=ocean_state, q_v=q_v0,
        )
        c_end = integrate_coupled_functional(c0, step_seg, n_segments=5, checkpoint=True)

        # RULE 0: Global moist enthalpy + slab heat budget closes to machine precision
        # under the exact spherical-cap cell areas that ``make_latlon_remapper`` conserves!
        def _spherical_cap_area(g):
            lat_e = np.asarray(g.lat_v, dtype=np.float64)
            dlon = 2.0 * np.pi / float(g.n_lon)
            row_area = (constants.R_earth ** 2) * (np.sin(lat_e[1:]) - np.sin(lat_e[:-1])) * dlon
            return jnp.broadcast_to(jnp.asarray(row_area)[:, None], (g.n_lat, g.n_lon))

        atm_area = _spherical_cap_area(atm_grid)
        ocn_area = _spherical_cap_area(ocn_grid)
        E0 = coupled_total_energy(c0, sigma, atm_area, ocn_area, slab_cfg)
        E1 = coupled_total_energy(c_end, sigma, atm_area, ocn_area, slab_cfg)
        ext_in = jnp.sum(ocn_area * (c_end.net_rad_abs_int + c_end.freeze_int))
        residual = float((E1 - E0) - ext_in)
        # Relative to total stored energy (~1e24 J) E1 - E0 is float64 machine precision,
        # and computing ΔE directly from state differences avoids subtracting ~1e24 J totals.
        assert abs(residual) / abs(float(E0)) < 1e-13
        p_half0 = sigma.pressure_at_half(c0.atm_state.p_s.data)
        dp0 = p_half0[..., 1:] - p_half0[..., :-1]
        dE_atm = jnp.sum(
            atm_area
            * jnp.sum(
                (constants.c_pd * (c_end.atm_state.T.data - c0.atm_state.T.data)
                 + constants.L_v * (c_end.q_v - c0.q_v)
                 + 0.5 * (c_end.atm_state.u.data ** 2 - c0.atm_state.u.data ** 2
                          + c_end.atm_state.v.data ** 2 - c0.atm_state.v.data ** 2))
                * (dp0 / constants.g),
                axis=-1,
            )
        )
        C_mix = slab_cfg.rho_ocean * slab_cfg.c_ocean * slab_cfg.h_mix
        dE_ocn = jnp.sum(ocn_area * C_mix * (c_end.ocean_state.T_sfc.data - c0.ocean_state.T_sfc.data))
        residual_diff = float((dE_atm + dE_ocn) - ext_in)
        # T_sfc (~296 K) changes by ~4e-3 K over 5 steps, so 1 ULP of T_sfc is
        # ~1e-11 of ext_in (and ~1e-15 of E0).
        assert abs(residual_diff) / abs(float(ext_in)) < 1e-10

        # Non-vacuous control: omitting the atmospheric moisture tendency leaks L_v * E!
        c_broken = c_end._replace(q_v=q_v0)
        E1_broken = coupled_total_energy(c_broken, sigma, atm_area, ocn_area, slab_cfg)
        assert abs(float((E1_broken - E0) - ext_in)) / abs(float(ext_in)) > 0.05

        # End-to-end jax.grad wrt initial SST perturbation matches central finite differences
        def _loss(delta_sst):
            ocn = ocean_state._replace(
                T_sfc=ocean_state.T_sfc.replace(data=ocean_state.T_sfc.data + delta_sst)
            )
            carry = CoupledFunctionalCarry(atm_state=atm_state, ocean_state=ocn, q_v=q_v0)
            out = integrate_coupled_functional(carry, step_seg, n_segments=5, checkpoint=True)
            return jnp.mean(out.atm_state.T.data[..., -1]) + 0.5 * jnp.mean(out.q_v[..., -1] * 1e3)

        zeros_ocn = jnp.zeros((8, 16))
        g_ad = jax.grad(_loss)(zeros_ocn)
        assert jnp.all(jnp.isfinite(g_ad))
        assert float(jnp.max(jnp.abs(g_ad))) > 0.0

        # Spot-check directional derivative against central FD (eps=1e-4 balances
        # float64 cancellation on O(300 K) mean T against O(eps^2) truncation).
        direction = jnp.cos(jnp.asarray(ocn_grid.grid_lat))
        eps = 1e-4
        fd = float((_loss(eps * direction) - _loss(-eps * direction)) / (2.0 * eps))
        ad_dir = float(jnp.sum(g_ad * direction))
        np.testing.assert_allclose(ad_dir, fd, rtol=1e-6, atol=1e-9)

    def test_3d_ocean_functional_coupled_grad_finite_and_accurate(self):
        grid = create_latlon_grid(n_lat=6, n_lon=12)
        sigma = create_sigma_coordinate(n_levels=3)
        z = create_ocean_z_star(n_levels=3, H_max=3000.0)
        H_bathy, land_mask = idealized_bathymetry_latlon_cgrid(
            grid, H_max=3000.0, land_lat_threshold=90.0,
        )
        ocfg = LatLonCGridOceanConfig.from_flat(
            barotropic_solver="explicit_substep",
            n_barotropic_substeps=3,
            momentum_time_integrator="euler",
            pgf_scheme="smc03",
            implicit_vertical_mixing=True,
            A_h=2.0e4,
        )
        ocean_model = LatLonCGridOceanModel(grid, z, ocfg)
        ocean_state0 = rest_state_latlon_cgrid_ocean(
            grid, z, T_water_init_C=16.0, T_deep=4.0, S_uniform=35.0,
            land_mask_override=land_mask, H_bathy_override=H_bathy,
        )
        ocean_model.prime_step_caches(ocean_state0)
        ocean_model._ensure_vertex_mask(ocean_state0)

        atm_state0 = HydrostaticState(
            u=Field(jnp.full((6, 12, 3), 3.0), name="u"),
            v=Field(jnp.full((6, 12, 3), 1.0), name="v"),
            T=Field(jnp.full((6, 12, 3), 287.0), name="T"),  # const-ok: test temperature in K
            p_s=Field(jnp.full((6, 12), 100500.0), name="p_s"),
            phis=Field(jnp.zeros((6, 12)), name="phis"),
        )

        step_seg = make_coupled_functional_step(
            atm_step_fn=lambda st, _dt: st,
            sigma=sigma,
            atm_dt=200.0,
            n_atm_substeps=2,
            ocean_model=ocean_model,
            ocean_dt=200.0,
            sw_down=180.0,
            lw_down=310.0,
        )

        def _loss_3d(dT_atm):
            atm = atm_state0._replace(
                T=atm_state0.T.replace(data=atm_state0.T.data + dT_atm)
            )
            c = CoupledFunctionalCarry(atm_state=atm, ocean_state=ocean_state0)
            out = integrate_coupled_functional(c, step_seg, n_segments=2, checkpoint=True)
            return jnp.mean(out.ocean_state.T.data[..., 0])

        g_atm = jax.grad(_loss_3d)(jnp.zeros_like(atm_state0.T.data))
        assert jnp.all(jnp.isfinite(g_atm))
        # Lowest atmospheric level warms ocean surface -> strictly positive gradient!
        assert float(jnp.mean(g_atm[..., -1])) > 0.0

        dir_3d = jnp.zeros_like(atm_state0.T.data).at[..., -1].set(1.0)
        eps = 1e-4
        fd = float((_loss_3d(eps * dir_3d) - _loss_3d(-eps * dir_3d)) / (2.0 * eps))
        ad = float(jnp.sum(g_atm * dir_3d))
        np.testing.assert_allclose(ad, fd, rtol=1e-4, atol=1e-8)
