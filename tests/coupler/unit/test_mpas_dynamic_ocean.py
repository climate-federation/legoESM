"""Voronoi/MPAS 3-D dynamic-ocean coupler wiring: ``_init_mpas_dynamic_ocean``.

Exercises the driver-side wiring in isolation (no full atm/land/ice spin-up),
mirroring ``test_tripole_dynamic_ocean`` for the MPAS path:
  * the dynamic-ocean dispatch ACCEPTS a VoronoiMesh ocean grid and builds the
    OMIP NEMO-match MPAS recipe with the two coupled overlays
    (surface_forcing scheme='none', and it keeps the water it receives);
  * the stratified rest cold-start IC is finite, physical, all-ocean;
  * ``_ocean_surface_KuvC`` reads back (nCells,) SST [K] + Perot-reconstructed
    surface currents (geographic east/north);
  * ONE ocean step from the cold start does not NaN (stability sanity).

Small ico level-2 mesh (162 cells) — fast, CPU-only.
"""

import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

_NLEV = 5
_H_MAX = 4000.0
_T_SFC_MEAN = 293.0          # K


def _build_mpas_driver(level=2, ocean_ic="rest", H_max=_H_MAX, **coupled):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from legoesm.driver.coupled_config import CoupledConfig

    mesh = create_voronoi_mesh(level)
    cfg = CoupledConfig(
        ocean_mode="dynamic", ocean_ic=ocean_ic,
        ocean_nlev=_NLEV, ocean_H_max_m=H_max, ocean_dt_s=300.0,
        **coupled,
    )
    drv = CoupledESMDriver.__new__(CoupledESMDriver)
    # production always builds _atm first; no-geography stub
    drv._atm = SimpleNamespace(config=SimpleNamespace(geography=None))
    drv.coupled_cfg = cfg
    drv._ocean_grid = mesh
    # Dispatch through the public entry so we also cover the VoronoiMesh branch.
    drv._init_dynamic_ocean(_T_SFC_MEAN)
    return drv, mesh


class TestMPASDynamicOcean(unittest.TestCase):

    def test_deepmip_eocene_profile_values(self):
        from legoesm.ocean.init_mpas import deepmip_eocene_temperature_C
        T = deepmip_eocene_temperature_C(np.deg2rad([0.0, 60.0, 90.0]),
                                         [0.0, 1500.0, 3000.0, 5000.0])
        np.testing.assert_allclose(T, [[40.0, 28.5, 17.0, 17.0],
                                       [27.5, 22.25, 17.0, 17.0],
                                       [15.0, 16.0, 17.0, 17.0]], rtol=0, atol=1e-12)

    def test_deepmip_eocene_cold_start(self):
        from legoesm.ocean.init_mpas import deepmip_eocene_temperature_C
        drv, mesh = _build_mpas_driver(ocean_ic="deepmip_eocene", H_max=6000.0)
        st = drv._ocean_state
        depth = -np.asarray(drv._ocean_z_coord.z_full_ref)
        want = deepmip_eocene_temperature_C(np.asarray(mesh.latCell), depth)
        T = np.asarray(st.T.data)
        np.testing.assert_array_equal(T, want.astype(T.dtype))
        S = np.asarray(st.S.data)
        self.assertTrue(np.all(S == np.asarray(34.7, dtype=S.dtype)))
        self.assertTrue(np.all(np.asarray(st.u.data) == 0.0))
        # the levels straddle 3 km: blended above, 17 degC below
        self.assertTrue(depth.min() < 3000.0 < depth.max())
        self.assertTrue(np.all(T[:, depth > 3000.0] == 17.0))

    def test_dispatch_builds_mpas_with_coupled_overlays(self):
        from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
        drv, _ = _build_mpas_driver()
        self.assertTrue(drv._is_dynamic_ocean)
        self.assertTrue(drv._ocean_is_mpas)
        self.assertIsInstance(drv._ocean_model, MPASOceanModel)
        cfg = drv._ocean_model.config
        # The two coupled-run overlays on the proven OMIP recipe.
        self.assertEqual(cfg.physics.surface_forcing.scheme, "none")
        self.assertFalse(cfg.normalize_freshwater)

    def test_the_coupled_ocean_keeps_its_water_and_the_ledger_counts_what_it_got(self):
        """Two coupling steps (four ocean steps) under rain, evaporation and rivers
        that do not balance.  With the option named, the mean is gone and the
        ledger says so instead of the fluxes handed over."""
        from legoesm import constants
        from legoesm.ocean.freshwater import FreshwaterForcing
        from legoesm.ocean.state import OceanSurfaceForcing
        dt = 600.0
        for normalize in (False, True):
            drv, mesh = _build_mpas_driver(mpas_normalize_freshwater=normalize)
            n, area = mesh.nCells, np.asarray(mesh.areaCell)
            z = jnp.zeros(n)
            lat = np.asarray(mesh.latCell)
            fw = FreshwaterForcing(precip=jnp.asarray(1e-4 * (1 + np.cos(lat))),
                                   evap=jnp.asarray(3e-5 * np.cos(lat) ** 2),
                                   runoff=jnp.asarray(2e-5 * (lat > 1.0)), ice_fw=z)
            sf = OceanSurfaceForcing(q_net=z, sw_down=z, tau_x=z, tau_y=z, salt_flux=z)
            drv._ocean_spmd_mesh = drv._sharded_ocean_step = None
            drv._ocean_area_w = mesh.grid_area
            drv._assemble_ocean_forcing = lambda atm: (sf, fw)
            drv._add_water_heat = lambda sf, fw, atm: sf
            eta0 = np.asarray(drv._ocean_state.eta.data, dtype=np.float64)
            for _ in range(2):          # one diagnostic segment of two coupling steps
                drv._step_ocean(None, dt)
            got = constants.rho_ocean * np.sum(
                area * (np.asarray(drv._ocean_state.eta.data, dtype=np.float64) - eta0)) / (2 * dt)
            handed = np.sum(area * np.asarray(fw.precip - fw.evap + fw.runoff))
            ledger = float(drv._ocean_received_ranklocal) / (2 * dt)
            tol = 1e-4 * handed          # the ocean state is stored in 32 bit
            self.assertAlmostEqual(got, 0.0 if normalize else handed, delta=tol)
            self.assertAlmostEqual(ledger, got, delta=tol)

        # On several ranks only the owned cells count: the halo cells are duplicates.
        own = lat > 0.2
        drv._atm._voronoi_layout = SimpleNamespace(owned_mask_cells=jnp.asarray(own))
        eta0 = np.asarray(drv._ocean_state.eta.data, dtype=np.float64)
        drv._ocean_received_ranklocal = None
        drv._step_ocean(None, dt)
        rise = np.asarray(drv._ocean_state.eta.data, dtype=np.float64) - eta0
        self.assertAlmostEqual(float(drv._ocean_received_ranklocal) / dt,
                               constants.rho_ocean * np.sum((area * rise)[own]) / dt, delta=tol)

    def test_several_processes_are_refused(self):
        """Without the global mean nothing else stops the ocean, which gets no halo exchange."""
        from unittest import mock
        with mock.patch("legoesm.parallel.reductions.mpi_world_size", return_value=2):
            with self.assertRaisesRegex(NotImplementedError, "one process only"):
                _build_mpas_driver()

    def test_cold_start_ic_finite_and_all_ocean(self):
        drv, mesh = _build_mpas_driver()
        st = drv._ocean_state
        T = np.asarray(st.T.data)
        S = np.asarray(st.S.data)
        self.assertEqual(T.shape, (mesh.nCells, _NLEV))
        self.assertTrue(np.all(np.isfinite(T)) and np.all(np.isfinite(S)))
        # Zero-velocity rest start.
        self.assertTrue(np.all(np.asarray(st.u.data) == 0.0))
        # land_lat_threshold=90 => all-ocean aquaplanet (mask==1 everywhere).
        frac = float(jnp.mean(drv._ocean_land_mask))
        self.assertAlmostEqual(frac, 1.0, places=6)
        # Surface layer near the atmosphere's mean SST (293 K -> ~20 degC).
        self.assertGreater(float(T[:, 0].mean()), 15.0)
        self.assertLess(float(T[:, 0].mean()), 25.0)

    def test_surface_readback_sst_and_currents(self):
        drv, mesh = _build_mpas_driver()
        sst, u_e, v_n = drv._ocean_surface_KuvC()
        for name, a in (("sst", sst), ("u_east", u_e), ("v_north", v_n)):
            arr = np.asarray(a)
            self.assertEqual(arr.shape, (mesh.nCells,), f"{name} wrong shape")
            self.assertTrue(np.all(np.isfinite(arr)), f"{name} non-finite")
        # SST is Kelvin (top-level T[degC] + T_freeze), physical band.
        self.assertGreater(float(np.asarray(sst).min()), 250.0)
        self.assertLess(float(np.asarray(sst).max()), 320.0)
        # Rest start => zero surface currents.
        self.assertTrue(np.allclose(np.asarray(u_e), 0.0))
        self.assertTrue(np.allclose(np.asarray(v_n), 0.0))

    def test_one_ocean_step_does_not_nan(self):
        drv, _ = _build_mpas_driver()
        st1 = drv._ocean_model.step(drv._ocean_state, 300.0)
        for name, arr in (("T", st1.T.data), ("S", st1.S.data),
                          ("u", st1.u.data), ("eta", st1.eta.data)):
            self.assertTrue(np.all(np.isfinite(np.asarray(arr))),
                            f"{name} non-finite after one step")
        umax = float(jnp.max(jnp.abs(st1.u.data)))
        self.assertLess(umax, 5.0, f"max|u|={umax} m/s after one cold-start step")

    def test_ocean_steps_and_responds_to_wind_stress(self):
        """PROOF the ocean actually STEPS and responds (not a no-op): the coupled
        path forces the MPAS ocean with an EXTERNAL ``OceanSurfaceForcing``
        (config surface_forcing scheme='none'), so a nonzero wind stress must
        spin up edge-normal currents from the rest cold start — and the coupler
        surface readback (``_ocean_surface_KuvC``) must then reflect them."""
        from legoesm.ocean.state import OceanSurfaceForcing
        drv, mesh = _build_mpas_driver()
        _dt = drv._ocean_state.u.data.dtype          # match the ocean storage dtype
        z = jnp.zeros((mesh.nCells,), dtype=_dt)
        tau = jnp.full((mesh.nCells,), 0.1, dtype=_dt)  # 0.1 Pa uniform zonal stress
        sf = OceanSurfaceForcing(sw_down=z, q_net=z, tau_x=tau, tau_y=z,
                                 salt_flux=z, freshwater=None)
        self.assertEqual(drv._ocean_model.config.physics.surface_forcing.scheme,
                         "none")
        st = drv._ocean_state
        self.assertEqual(float(jnp.max(jnp.abs(st.u.data))), 0.0)  # rest start
        for _ in range(10):
            st = drv._ocean_model.step(st, 300.0, surface_forcing=sf)
        umax = float(jnp.max(jnp.abs(st.u.data)))
        self.assertTrue(np.isfinite(umax))
        self.assertGreater(umax, 0.0, "wind stress spun up NO current — the "
                           "external surface_forcing is not reaching the ocean")
        # The coupler reads currents back from the STEPPED state.
        drv._ocean_state = st
        _, u_east, v_north = drv._ocean_surface_KuvC()
        self.assertGreater(
            float(jnp.max(jnp.abs(u_east)) + jnp.max(jnp.abs(v_north))), 0.0,
            "surface-current readback is zero after a forced step")

    def test_dispatch_rejects_cube_like_grid(self):
        """A non-Voronoi, non-LatLon, non-fold ocean grid is still rejected."""
        from legoesm.driver.coupled_esm_driver import CoupledESMDriver
        from legoesm.driver.coupled_config import CoupledConfig

        class _FakeCube:
            pass

        cfg = CoupledConfig(ocean_mode="dynamic", ocean_ic="rest")
        drv = CoupledESMDriver.__new__(CoupledESMDriver)
        # production always builds _atm first; no-geography stub
        drv._atm = SimpleNamespace(config=SimpleNamespace(geography=None))
        drv.coupled_cfg = cfg
        drv._ocean_grid = _FakeCube()
        with self.assertRaises(ValueError):
            drv._init_dynamic_ocean(285.0)

    def test_ocean_checkpoint_restore_reset_handles_mpas_state(self):
        """Regression (codex HIGH): load_coupled_checkpoint resets the ocean's
        static geometry from the fresh init.  MPASOceanState carries H_bathy + a
        cell land_mask but has NO edge u/v masks (its mesh geometry lives on the
        model, not the state): an unguarded reset of the lat-lon C-grid face
        masks crashed the voronoi dynamic-ocean restore."""
        from legoesm.driver.coupled_esm_driver import _flatten_pytree_to_npz
        drv, _ = _build_mpas_driver()
        drv._ocean_spmd_mesh = drv._sfc_state = None  # set by the constructor
        fresh = drv._ocean_state
        self.assertFalse(hasattr(fresh, "u_mask"))
        saved = fresh._replace(
            T=fresh.T.replace(data=fresh.T.data + 1.5),
            H_bathy=fresh.H_bathy.replace(data=fresh.H_bathy.data + 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "coupled_day_0005.npz",
                     _ckpt_version=drv._CKPT_VERSION,
                     _ckpt_ocean3d_shape=saved.T.data.shape,
                     **_flatten_pytree_to_npz(saved, "ocean3d_"))
            drv.load_coupled_checkpoint(5.0, checkpoint_dir=tmp)
        restored = drv._ocean_state
        np.testing.assert_array_equal(restored.T.data, saved.T.data)
        self.assertIs(restored.land_mask, fresh.land_mask)
        self.assertIs(restored.H_bathy, fresh.H_bathy)


if __name__ == "__main__":
    unittest.main()
