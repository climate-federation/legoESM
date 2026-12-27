"""3D-ocean surface forcing must not treat ice-covered cells as ice-free.

Regression for the energy+mass leak where ``_assemble_ocean_forcing`` built the
prognostic-ocean surface forcing from the FULL-CELL open-water (ocean-tile)
fluxes with NO ``f_ocean`` scaling and delivered the ice-melt freshwater
(``ice_fw``) WITHOUT the ice back-reaction heat / salt / stress the ice model
already computed on ``_last_sfc_response``.  Net over an ice-covered cell: the
ocean was heated / evaporated / wind-stressed as if ICE-FREE and the melt water
arrived without its melt heat.

The fix:

  * scales the open-water fluxes (q_net, sw_down, tau, evap, precip) by
    ``f_ocean = f_water*(1 - ice_concentration)`` so the ice-covered fraction is
    NOT forced by the open-ocean bulk fluxes; and
  * ADDS the ice->ocean back-reaction from the blended ``_last_sfc_response``
    (``ocean_heat_extraction`` -> negative q_net, ``salt_flux`` -> +into ocean,
    ``ocean_stress_x/y`` -> ``-stress`` in the ocean's ``-tau`` convention),
    pairing the melt/freeze freshwater with its heat and salt.
"""

from __future__ import annotations

import types
import unittest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _with_real_ice_frac(stub):
    """Bind the driver's REAL sea-ice fraction methods onto a stub self.

    ``_assemble_ocean_forcing`` reads the ice concentration through
    ``self._ocean_ice_concentration`` -> ``self._slab_open_water_frac``; the
    stub runs that code, not a stand-in."""
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    for name in ("_ocean_ice_concentration", "_slab_open_water_frac"):
        setattr(stub, name, types.MethodType(getattr(CoupledESMDriver, name), stub))
    return stub


def _fake_tile(shape, *, lhflx=50.0, tau_x=0.0, tau_y=0.0):
    """Minimal ocean-tile response with the fields ``_assemble`` reads."""
    z = jnp.zeros(shape)
    return types.SimpleNamespace(
        albedo=jnp.full(shape, 0.06),
        lw_up=jnp.full(shape, 400.0),
        shflx=jnp.full(shape, 10.0),
        lhflx=jnp.full(shape, lhflx),   # >0 => evaporation
        # The driver reads the tile's WATER flux directly (never lhflx / L);
        # any nonzero mock value exercises the open-water scaling below.
        surface_mass_flux=jnp.full(shape, lhflx * 4.0e-7),
        tau_x=jnp.full(shape, tau_x),
        tau_y=jnp.full(shape, tau_y),
    )


def _prev(shape, *, ice_lake=0.0, ohe=0.0, salt=0.0, stress_x=0.0, stress_y=0.0):
    """Stub blended ``SurfaceToAtm`` carrying the ice->ocean back-reaction."""
    z = jnp.zeros(shape)
    return types.SimpleNamespace(
        freshwater_flux=z,
        river_runoff_flux=z,
        ice_lake_freshwater_flux=jnp.full(shape, ice_lake),  # ice melt (+into ocean)
        ocean_heat_extraction=jnp.full(shape, ohe),          # +ocean LOSES heat
        salt_flux=jnp.full(shape, salt),                     # +into ocean
        ocean_stress_x=jnp.full(shape, stress_x),            # +eastward force ON ocean
        ocean_stress_y=jnp.full(shape, stress_y),
    )


def _assemble(conc, prev, *, precip=2.0e-5, lhflx=50.0, tau_x=0.0, ice_config=None, f_land=0.0):
    """Call the real ``_assemble_ocean_forcing`` against a light stub self.

    ``conc`` is the prognostic ice concentration (shape (1, 2): an ice-free and
    an ice-covered cell); ``prev`` a stub lagged ``SurfaceToAtm``.
    """
    from unittest import mock
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver

    conc = jnp.asarray(conc)
    shape = conc.shape
    sst = jnp.full(shape, 290.0)
    cur = jnp.zeros(shape)
    z = jnp.zeros(shape)
    stub = types.SimpleNamespace(
        _coupler_cfg=None,
        _last_sfc_response=prev,
        _ocean_surface_KuvC=lambda: (sst, cur, cur),
        # Prognostic ice concentration + static tile config drive f_ocean.
        _sfc_state=types.SimpleNamespace(
            ice=types.SimpleNamespace(
                # single-category ice: dims carry no "category" axis, so
                # _total_ice_sic uses the concentration as-is (no sum). A real
                # Field exposes .dims; the stub must too.
                concentration=types.SimpleNamespace(
                    data=conc, dims=("lat", "lon")))),
        _tile_config=types.SimpleNamespace(
            f_land=jnp.full(shape, f_land), f_lake=z),
        _ice_config=ice_config,   # None => driver defaults to slab SeaIceConfig
    )
    atm_forcing = types.SimpleNamespace(
        sw_down=jnp.full(shape, 300.0),
        lw_down=jnp.full(shape, 350.0),
        precip_total=jnp.full(shape, precip),
    )
    with mock.patch(
        "legoesm.coupler.coupler.ocean_tile_response",
        return_value=_fake_tile(shape, lhflx=lhflx, tau_x=tau_x),
    ):
        return CoupledESMDriver._assemble_ocean_forcing(
            _with_real_ice_frac(stub), atm_forcing)


class TestOceanIceForcing(unittest.TestCase):
    def test_ice_cell_gets_open_water_flux_scaled_by_f_ocean(self):
        # Cell 0 ice-free (conc 0 => f_ocean 1); cell 1 conc 0.8 => f_ocean 0.2.
        conc = jnp.array([[0.0, 0.8]])
        sf, fw = _assemble(conc, _prev(conc.shape))  # zero back-reaction
        # q_net over the ice cell is 0.2x the ice-free cell (open-water scaling).
        self.assertNotAlmostEqual(float(sf.q_net[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(
            float(sf.q_net[0, 1]), 0.2 * float(sf.q_net[0, 0]), places=8
        )
        # Evaporation likewise: only the open-water fraction evaporates.
        self.assertNotAlmostEqual(float(fw.evap[0, 0]), 0.0, places=8)
        self.assertAlmostEqual(
            float(fw.evap[0, 1]), 0.2 * float(fw.evap[0, 0]), places=10
        )
        # Penetrating SW carries the open-water scaling.
        self.assertAlmostEqual(
            float(sf.sw_down[0, 1]), 0.2 * float(sf.sw_down[0, 0]), places=8
        )
        # Precip is delivered on the WATER fraction over the ice cell: the stub
        # uses the default (slab) ice model with no snow reservoir and f_land=0
        # (f_water=1), so both cells get the full water-fraction precip (H2 fix)
        # -- NOT f_ocean-scaled.
        self.assertAlmostEqual(
            float(fw.precip[0, 1]), float(fw.precip[0, 0]), places=12
        )

    def test_ice_free_cell_byte_identical_to_full_cell(self):
        # conc 0 everywhere => f_ocean 1 => open-water fluxes unscaled and the
        # (zero) back-reaction leaves q_net exactly the full-cell open-water value.
        conc = jnp.zeros((1, 2))
        sf, _ = _assemble(conc, _prev(conc.shape))
        sw_net = jnp.full(conc.shape, 300.0) * (1.0 - 0.06)
        q_open = sw_net + 350.0 - 400.0 - 10.0 - 50.0
        self.assertTrue(bool(jnp.allclose(sf.q_net, q_open, atol=1e-9)))

    def test_melt_freshwater_arrives_with_heat_salt_and_stress(self):
        # Ice cell (conc 0.8) with melt water M, basal heat extraction H>0,
        # brine salt S_b, and ice stress T_s.  The melt water must NOT arrive
        # without its heat/salt/stress (the closed leak).
        conc = jnp.array([[0.0, 0.8]])
        M, H, S_b, T_s = 4.0e-6, 25.0, 1.0e-6, 0.05
        base_sf, base_fw = _assemble(conc, _prev(conc.shape))  # no back-reaction
        sf, fw = _assemble(
            conc,
            _prev(conc.shape, ice_lake=M, ohe=H, salt=S_b, stress_x=T_s),
            tau_x=0.0,
        )
        ice = (0, 1)
        # Melt freshwater delivered.
        self.assertAlmostEqual(float(fw.ice_fw[ice]), M, places=12)
        self.assertGreater(float(fw.ice_fw[ice]), 0.0)
        # ...and it is PAIRED with heat: q_net drops by exactly the extraction H
        # (ocean_heat_extraction is +ocean-loses; q_net is +into ocean => -H).
        self.assertAlmostEqual(
            float(sf.q_net[ice] - base_sf.q_net[ice]), -H, places=8
        )
        # Not "freshwater without heat": the back-reaction moved q_net.
        self.assertGreater(abs(float(sf.q_net[ice] - base_sf.q_net[ice])), 0.0)
        # Brine salt delivered +into ocean.
        self.assertAlmostEqual(float(sf.salt_flux[ice]), S_b, places=12)
        self.assertGreater(float(sf.salt_flux[ice]), 0.0)
        # Ice stress applied in the ocean's -tau convention (force ON ocean = +T_s
        # => feed -T_s so the ocean core's -tau yields +T_s); open-water tau is 0.
        self.assertAlmostEqual(float(sf.tau_x[ice]), -T_s, places=10)

    def test_precip_over_slab_ice_excludes_land_fraction(self):
        # THE discriminating case (F5): with f_land > 0 the three candidate
        # policies give DIFFERENT ocean direct-precip, so this separates the
        # correct fix from both the pre-fix bug AND the naive over-fix.  Slab
        # ice (default, no snow reservoir) over a cell that is part land,
        # part open water, part ice:
        #   f_land = 0.3, f_lake = 0, conc = 0.5  =>
        #   f_water = 1 - f_land - f_lake = 0.7 ; f_ocean = f_water*(1-conc) = 0.35
        # Correct (f_water*P):   precip = 0.7 * P      <- ships this
        # Pre-fix bug (f_ocean*P): precip = 0.35 * P   (drops the f_ice=0.35 share)
        # Over-fix (full-cell P):  precip = 1.0 * P     (double-counts land 0.3*P,
        #                                                already returned via runoff)
        P = 2.0e-5
        conc = jnp.array([[0.5, 0.5]])
        _, fw = _assemble(conc, _prev(conc.shape), precip=P, f_land=0.3)
        # Both cells identical (same f_land, conc), so check cell 0.
        self.assertAlmostEqual(float(fw.precip[0, 0]), 0.7 * P, places=12,
                               msg="slab ice must deliver f_water*P (open water "
                                   "+ ice), not f_ocean*P (drops ice share) or "
                                   "full-cell P (double-counts land runoff)")

    def test_precip_over_v2_ice_keeps_open_water_scaling(self):
        # v2 / new-physics ice OWNS a snow reservoir and routes the ice-fraction
        # precip to the ocean via freshwater_flux, so the DIRECT channel must
        # keep the open-water share f_ocean*P -- delivering f_water*P here would
        # double-count the ice-routed water.  Enable a new-physics gate (brine).
        from legoesm.ice.config import BrineConfig, SeaIceConfig
        v2 = SeaIceConfig(brine=BrineConfig(enabled=True))
        P = 2.0e-5
        conc = jnp.array([[0.5, 0.5]])
        _, fw = _assemble(conc, _prev(conc.shape), precip=P, f_land=0.3,
                          ice_config=v2)
        # f_ocean = f_water*(1-conc) = 0.7*0.5 = 0.35
        self.assertAlmostEqual(float(fw.precip[0, 0]), 0.35 * P, places=12,
                               msg="v2 ice must keep f_ocean*P; the ice tile "
                                   "returns the ice-fraction precip separately")

    def test_no_ice_tile_is_full_cell(self):
        # Missing _sfc_state (no ice tile) => f_ocean falls back to 1.0.
        from unittest import mock
        from legoesm.driver.coupled_esm_driver import CoupledESMDriver

        shape = (1, 2)
        z = jnp.zeros(shape)
        stub = types.SimpleNamespace(
            _coupler_cfg=None,
            _last_sfc_response=None,
            _ocean_surface_KuvC=lambda: (jnp.full(shape, 290.0), z, z),
        )
        atm_forcing = types.SimpleNamespace(
            sw_down=jnp.full(shape, 300.0),
            lw_down=jnp.full(shape, 350.0),
            precip_total=jnp.full(shape, 2.0e-5),
        )
        with mock.patch(
            "legoesm.coupler.coupler.ocean_tile_response",
            return_value=_fake_tile(shape),
        ):
            sf, _ = CoupledESMDriver._assemble_ocean_forcing(
                _with_real_ice_frac(stub), atm_forcing)
        q_open = 300.0 * (1.0 - 0.06) + 350.0 - 400.0 - 10.0 - 50.0
        self.assertTrue(bool(jnp.allclose(sf.q_net, q_open, atol=1e-9)))


if __name__ == "__main__":
    unittest.main()


class TestSlabOceanUnderIce(unittest.TestCase):
    """The SLAB ocean must receive its open-ocean atmospheric fluxes only over the
    ice-free fraction ``1 - sic`` (the ice-covered part is forced by the ice
    tile), the slab analogue of the 3D-ocean ``f_ocean`` scaling above."""

    def test_slab_surface_energy_scaled_by_open_water_fraction(self):
        from legoesm.core.coupling_fields import AtmToSurface
        from legoesm.driver.coupled_esm_driver import CoupledESMDriver
        from legoesm.ocean.simple_ocean import (
            SimpleOceanConfig, init_slab_state, make_ocean,
        )

        conc = jnp.asarray([[0.0, 0.75]])
        shape = conc.shape
        z = jnp.zeros(shape)
        forcing = AtmToSurface(
            sw_down=z + 200.0, lw_down=z + 300.0, precip_total=z,
            precip_snow=z, T_lowest=z + 285.0, q_lowest=z + 0.006,
            u_lowest=z + 5.0, v_lowest=z, p_lowest=z + 1.0e5,
            p_surface=z + 1.01e5, rho_lowest=z + 1.2, cos_zenith=z + 0.5,
            co2_ppmv=z + 415.0, has_radiation=jnp.array(1.0),
            has_precipitation=jnp.array(1.0),
        )
        cfg = SimpleOceanConfig(mode="slab")
        st0 = init_slab_state(shape, T_sfc_init=290.0)
        from legoesm.driver.coupled_config import CoupledConfig
        stub = types.SimpleNamespace(
            coupled_cfg=CoupledConfig(),
            _is_dynamic_ocean=False,
            _ocean_step=make_ocean(cfg),
            _ocean_state=st0,
            _grid_remapper=None,
            _sfc_state=types.SimpleNamespace(
                ice=types.SimpleNamespace(
                    concentration=types.SimpleNamespace(
                        data=conc, dims=("lat", "lon")))),
        )
        stub._slab_open_water_frac = (
            lambda: CoupledESMDriver._slab_open_water_frac(stub))
        dt = 3600.0
        CoupledESMDriver._step_ocean(stub, forcing, dt)

        C_mix = cfg.rho_ocean * cfg.c_ocean * cfg.h_mix
        heat_in = C_mix * (stub._ocean_state.T_sfc.data - 290.0) / dt  # W/m2
        q_open = float(heat_in[0, 0])       # ice-free cell: full surface flux
        self.assertGreater(abs(q_open), 1.0)
        # Ice-covered cell (same SST and forcing): (1 - sic) of that flux.
        self.assertAlmostEqual(float(heat_in[0, 1]), 0.25 * q_open, places=6)
