"""CMOR radiation/turbulent-flux feed on the MPAS lane (2026-07-24).

The first ClimateEval scorecard ran with rlut/rsut/rsdt/hfss/hfls/evspsbl
absent (the lean MPAS loop never exported them), so the radiation-budget and
surface-flux suites were skipped.  This covers the new chain:

  - ``_pack_hydrostatic_tendencies`` TOA kwargs (radiation packer) — CMOR
    sign conventions, None default byte-identical.
  - ``DiagnosticCollector.feed_cmip_accumulators_native`` new kwargs — shape
    validation (transactional PHASE 1), IDW-exact uniform-field regrid,
    fed evspsbl (the turbulence water flux, never hfls / L_v), absent when unfed.
"""

import jax
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.field import Field
from legoesm.driver.diagnostics import DiagnosticCollector
from legoesm.io.cmor_output import CMIP6_PLEV19
from legoesm.grids.factory import create_grid

jax.config.update("jax_enable_x64", True)

NLEV = 6


def _as_driver(ns):
    """Bind the ``ModelDriver`` methods the CMOR feed calls on ``self``.

    ``types.SimpleNamespace`` stand-ins cannot inherit them, and the feed
    delegates its native-field construction to ``_mpas_cmip_native_kwargs``
    (shared with the multi-rank gather path).
    """
    import functools
    from legoesm.driver.model_driver import ModelDriver
    ns._mpas_cmip_native_kwargs = functools.partial(
        ModelDriver._mpas_cmip_native_kwargs, ns)
    return ns


@pytest.fixture(scope="module")
def mesh():
    return create_grid("mpas", 2, lloyd_iterations=10)


def _make_collector(mesh, cloud_config=None):
    sigma_full = np.linspace(0.05, 0.98, NLEV)
    dsigma = np.full(NLEV, 1.0 / NLEV)
    dc = DiagnosticCollector(
        nlev=NLEV, sigma_full=sigma_full, dsigma=dsigma,
        experiment_id="amip", monthly_means=True,
        cmip_output=True, n_days=30, output_dir=None,
        cmip_resolution_deg=10.0, start_year=1979,
        cloud_config=cloud_config,
    )
    dc.set_cmip_grid_info(grid_type="mpas", grid=mesh, start_year=1979)
    return dc, sigma_full


def _base_fields(mesh, sigma_full):
    latc = np.asarray(mesh.latCell)
    n = int(mesh.nCells)
    T = 250.0 + 40.0 * sigma_full[None, :] + 10.0 * np.cos(latc)[:, None]
    return dict(
        T=T, p_s=np.full(n, 1.0e5), lat_deg=np.degrees(latc),
        phis=np.zeros(n))


FLUXES = dict(rlut=238.0, rsut=99.0, rsdt=340.0, hfss=17.0, hfls=88.0,
              # The water flux is FED (turbulence evap_sfc, slot 13), never
              # derived from hfls: a value hfls / L_v would not give.
              evspsbl=3.2e-5,
              # Clear-sky pair (#843): physically rsutcs <= rsut (clear sky
              # reflects LESS) and rlutcs >= rlut (clear sky emits MORE).
              rsutcs=77.0, rlutcs=262.0)


class TestFeed:
    def test_flux_fields_reach_monthly_accumulator(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        fed = dc.feed_cmip_accumulators_native(
            day=15.0, **f,
            **{k: np.full(n, v) for k, v in FLUXES.items()})
        assert fed is True
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        # Uniform fields -> IDW (partition of unity) regrid is EXACT.
        for k, v in FLUXES.items():
            np.testing.assert_allclose(out[f"field_2d_{k}"], v, rtol=1e-9)
        # ...and the water is the fed value, not a latent-heat inverse.
        assert abs(out["field_2d_evspsbl"].mean()
                   / (FLUXES["hfls"] / constants.L_v) - 1.0) > 0.05

    def test_wrong_shape_raises_and_commits_nothing(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        with pytest.raises(ValueError, match="rlut"):
            dc.feed_cmip_accumulators_native(
                day=15.0, **f, rlut=np.full((n, 2), 238.0))
        # Transactional: the malformed feed committed NOTHING.
        assert dc._spatial_monthly._max_count_ever == 0

    def test_absent_fluxes_backward_compatible(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        dc.feed_cmip_accumulators_native(day=15.0, **f)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        for k in FLUXES:
            assert f"field_2d_{k}" not in out


class TestRadiationPacker:
    def _pack(self, mesh, **kw):
        from legoesm.atmosphere.physics.radiation.integration import (
            _pack_hydrostatic_tendencies,
        )
        import jax.numpy as jnp
        from legoesm.core.state import MPASHydrostaticState

        n = int(mesh.nCells)
        ne = int(mesh.nEdges)
        z2 = jnp.zeros(n)
        state = MPASHydrostaticState(
            u=Field(data=jnp.zeros((ne, NLEV)), name="u",
                    dims=("edge", "level"), units="m/s"),
            T=Field(data=jnp.full((n, NLEV), 260.0), name="T",
                    dims=("cell", "level"), units="K"),
            p_s=Field(data=z2 + 1e5, name="p_s", dims=("cell",), units="Pa"),
            phis=Field(data=z2, name="phis", dims=("cell",),
                       units="m^2/s^2"),
            tracers=None,
        )
        return _pack_hydrostatic_tendencies(
            jnp.zeros((n, NLEV)), state, (n, NLEV), (n,), **kw)

    def test_toa_fields_default_none(self, mesh):
        t = self._pack(mesh)
        assert t.sw_up_toa is None
        assert t.lw_up_toa is None
        assert t.sw_down_toa is None
        # Clear-sky pair (#843): default None => leaf absent, byte-identical.
        assert t.sw_up_toa_clr is None
        assert t.lw_up_toa_clr is None

    def test_toa_fields_packed_with_values(self, mesh):
        import jax.numpy as jnp
        n = int(mesh.nCells)
        t = self._pack(
            mesh,
            sw_up_toa=jnp.full(n, 99.0),
            lw_up_toa=jnp.full(n, 238.0),
            sw_down_toa=jnp.full(n, 340.0),
            sw_up_toa_clr=jnp.full(n, 77.0),
            lw_up_toa_clr=jnp.full(n, 262.0))
        np.testing.assert_allclose(np.asarray(t.sw_up_toa.data), 99.0)
        np.testing.assert_allclose(np.asarray(t.lw_up_toa.data), 238.0)
        np.testing.assert_allclose(np.asarray(t.sw_down_toa.data), 340.0)
        np.testing.assert_allclose(np.asarray(t.sw_up_toa_clr.data), 77.0)
        np.testing.assert_allclose(np.asarray(t.lw_up_toa_clr.data), 262.0)
        assert t.lw_up_toa.units == "W/m^2"
        assert t.lw_up_toa_clr.units == "W/m^2"


def _tend_with_extras():
    """A HydrostaticTendencies with distinct sentinel values in every CMOR
    diagnostic field (name = the field, so slot order is checkable)."""
    from legoesm.core.state import HydrostaticTendencies

    def _f(name, val):
        return Field(data=np.full(3, val), name=name, dims=("cell",),
                     units="W/m^2")
    _dyn = Field(data=np.zeros(3), name="dyn", dims=("cell",), units="1")
    return HydrostaticTendencies(
        du_dt=_dyn, dT_dt=_dyn, dp_s_dt=_dyn, dphis_dt=_dyn,
        sw_net_sfc=_f("sw_net", 1.0), lw_net_sfc=_f("lw_net", 2.0),
        precip=_f("precip", 3.0),
        lw_up_toa=_f("lw_up_toa", 4.0), sw_up_toa=_f("sw_up_toa", 5.0),
        sw_down_toa=_f("sw_down_toa", 6.0),
        shflx_sfc=_f("shflx", 7.0), lhflx_sfc=_f("lhflx", 8.0),
        sw_down_sfc=_f("sw_down_sfc", 9.0), lw_down_sfc=_f("lw_down_sfc", 10.0),
        sw_up_toa_clr=_f("sw_up_toa_clr", 11.0),
        lw_up_toa_clr=_f("lw_up_toa_clr", 12.0),
        sed_substeps_required=Field(
            data=np.full(3, 13, dtype=np.int32), name="sed_substeps_required",
            dims=("cell",), units="1"),
        evap_sfc=Field(data=np.full(3, 14.0e-5), name="evap_sfc",
                       dims=("cell",), units="kg/m^2/s"),
        tauu_tofd=_f("tauu_tofd",17.), tauv_tofd=_f("tauv_tofd",18.),
        tofd_ke_heat=_f("tofd_ke_heat",19.),tofd_energy_residual=_f("tofd_energy_residual",20.),
        tofd_momentum_u_residual=_f("tofd_momentum_u_residual",21.),
        tofd_momentum_v_residual=_f("tofd_momentum_v_residual",22.),
        shflx_land=_f("shflx_land", 23.0), lhflx_land=_f("lhflx_land", 24.0),
        evap_land=_f("evap_land", 25.0), taux_land=_f("taux_land", 26.0),
        tauy_land=_f("tauy_land", 27.0))


# The ONE slot contract both producers build from (core.state).  Spelled out
# here so a silent edit to the shared constant still has to face the explicit
# slot map below; a drift swaps rlut/rsut/rsdt, misindexes the land-forcing
# slots 8/9, or drops the clear-sky pair.
_EXTRA_ORDER = ("lw_up_toa", "sw_up_toa", "sw_down_toa",
                "shflx_sfc", "lhflx_sfc",
                "sw_down_sfc", "lw_down_sfc",
                "sw_up_toa_clr", "lw_up_toa_clr",
                # slot 12 (2026-09-22): the microphysics' required CFL
                # sedimentation sub-step count, so an overflow is visible in
                # a real run on BOTH producers.
                "sed_substeps_required",
                # slot 13: the water flux the column received (turbulence
                # evap_sfc) -- CMOR evspsbl / moisture closure, never hfls/L_v.
                "evap_sfc",
                # slot 14 (2026-10-10, F29): the frozen part of the precip,
                # the interactive land's snowfall.
                "precip_frozen",
                # slots 15-19 (P5c K3): the open-water share of the turbulent
                # exchange under the coupler ice/lake handback.
                "shflx_ow", "lhflx_ow", "evap_ow", "taux_ow", "tauy_ow",
                # slots 20-21 (#2573): the ice tile's turbulent heat fluxes
                # under sea_ice_flux_split.
                "shflx_ice", "lhflx_ice",
                # slots 22-24: surface stress (CMOR tauu/tauv) and the
                # convective precip (CMOR prc).
                "taux_sfc", "tauy_sfc", "precip_conv_sfc",
                # slot 25: net radiation absorbed above the model top (energy
                # budget sink).
                "rad_absorbed_above_top",
                # slots 26-31: TOFD diagnostics (tofd_beljaars), None when off.
                "tauu_tofd", "tauv_tofd", "tofd_ke_heat", "tofd_energy_residual",
                "tofd_momentum_u_residual", "tofd_momentum_v_residual",
                # slots 32-36: prescribed-land tile exchange, None when off.
                "shflx_land", "lhflx_land", "evap_land", "taux_land", "tauy_land",
                # slots 37-40: the sunlight at the surface by band and beam.
                "sw_down_sfc_vis_beam", "sw_down_sfc_vis_dif",
                "sw_down_sfc_nir_beam", "sw_down_sfc_nir_dif",
                # slot 41: the part of evap_sfc that left snow or ice.
                "evap_frozen_sfc",
                # slot 42: the heat of the water the sea takes and gives.
                "water_heat_sfc")


class TestSfcDiagContract:
    """Lock the 14-slot sfc_diag tuple contract of BOTH producers (serial
    primitive_eq_mpas._step_jit and MPI parallel.voronoi_mpi._step) and the
    driver consumer's slot mapping (3-7 all-sky fluxes, 8/9 land-forcing
    downwelling, 10/11 clear-sky)."""

    def test_shared_contract_is_the_one_both_producers_import(self):
        """Both producers must build ``_extras`` from the SAME constant — the
        drift that hand-maintained copies actually suffered: the MPI producer
        stopped at slot 7 while the consumer read slots 10/11, so a ONE-rank
        Voronoi MPI run (which _mpas_cmip_feed_enabled turns the feed ON for)
        accepted --clear-sky-diag and published no rsutcs/rlutcs."""
        from legoesm.core.state import (
            MPAS_SFC_DIAG_EXTRA_KEYS,
            MPAS_SFC_DIAG_MPI_UNPUBLISHED,
        )
        assert MPAS_SFC_DIAG_EXTRA_KEYS == _EXTRA_ORDER
        # Both modules must reference the shared name, not a literal copy.
        for mod, sym in (
            ("legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas",
             "MPAS_SFC_DIAG_EXTRA_KEYS"),
            ("legoesm.parallel.voronoi_mpi", "MPAS_SFC_DIAG_EXTRA_KEYS"),
            ("legoesm.parallel.voronoi_mpi", "MPAS_SFC_DIAG_MPI_UNPUBLISHED"),
        ):
            m = __import__(mod, fromlist=[sym])
            assert getattr(m, sym) is (
                MPAS_SFC_DIAG_EXTRA_KEYS
                if sym == "MPAS_SFC_DIAG_EXTRA_KEYS"
                else MPAS_SFC_DIAG_MPI_UNPUBLISHED), f"{mod}.{sym}"
        # The MPI lane may leave slots EMPTY but never SHORTEN the tuple: a
        # key it does not publish must still be a member of the contract.
        for _k in MPAS_SFC_DIAG_MPI_UNPUBLISHED:
            assert _k in MPAS_SFC_DIAG_EXTRA_KEYS
        # ...and it must NOT drop the clear-sky pair (the blocker above).
        assert "sw_up_toa_clr" not in MPAS_SFC_DIAG_MPI_UNPUBLISHED
        assert "lw_up_toa_clr" not in MPAS_SFC_DIAG_MPI_UNPUBLISHED
        # #1321: the surface downwelling pair is PUBLISHED on the MPI lane —
        # withholding it made _marshal_land_forcing return None every step, so
        # the interactive multilayer land silently never advanced.
        assert "sw_down_sfc" not in MPAS_SFC_DIAG_MPI_UNPUBLISHED
        assert "lw_down_sfc" not in MPAS_SFC_DIAG_MPI_UNPUBLISHED

    def test_mpi_producer_publishes_clear_sky_at_contract_slots(self):
        """Rebuild the MPI producer's extras expression on a tendency that
        carries every field: it must be 12 slots long with the clear-sky pair
        at 10/11 (an 8-slot tuple is the defect this locks out)."""
        from legoesm.core.state import (
            MPAS_SFC_DIAG_EXTRA_KEYS,
            MPAS_SFC_DIAG_MPI_UNPUBLISHED,
        )
        _pt = _tend_with_extras()
        _extras = tuple(
            None if _k in MPAS_SFC_DIAG_MPI_UNPUBLISHED
            else getattr(_pt, _k, None)
            for _k in MPAS_SFC_DIAG_EXTRA_KEYS)
        sfc = (_pt.sw_net_sfc, _pt.lw_net_sfc, _pt.precip) + _extras
        assert len(sfc) == 43
        assert [x.name for x in sfc[32:37]] == [
            "shflx_land", "lhflx_land", "evap_land", "taux_land", "tauy_land"]
        assert sfc[26].name == "tauu_tofd" and sfc[28].name == "tofd_ke_heat"
        assert sfc[10].name == "sw_up_toa_clr"   # rsutcs
        assert sfc[11].name == "lw_up_toa_clr"   # rlutcs
        # the MPI producer publishes the sub-step count at the same slot the
        # serial one does, so the driver's overflow report works on both
        from legoesm.driver.model_driver import _sed_substeps_slot
        assert _sed_substeps_slot() == 12
        assert sfc[12].name == "sed_substeps_required"
        # slot 13 is the water flux; the driver reads it through the same
        # contract-derived helper the sub-step slot uses
        from legoesm.driver.model_driver import _evap_sfc_slot
        assert _evap_sfc_slot() == 13
        assert sfc[13].name == "evap_sfc"
        # #1321: the land downwelling pair is now PUBLISHED at slots 8/9.
        # While it was withheld, ``_marshal_land_forcing``'s ``_sd[8] is None``
        # guard declined every step and the Richards soil never advanced.
        assert sfc[8].name == "sw_down_sfc"
        assert sfc[9].name == "lw_down_sfc"

    def test_producer_slot_order_matches_consumer(self):
        _pt = _tend_with_extras()
        _extras = tuple(getattr(_pt, _k, None) for _k in _EXTRA_ORDER)
        sfc_diag = (_pt.sw_net_sfc, _pt.lw_net_sfc, _pt.precip) + _extras
        assert len(sfc_diag) == 43
        # Consumer (_feed_mpas_cmip_accumulators): slot 3->rlut, 4->rsut,
        # 5->rsdt, 6->hfss, 7->hfls, 10->rsutcs, 11->rlutcs; slots 8/9 are
        # the _marshal_land_forcing downwelling pair.
        assert sfc_diag[3].name == "lw_up_toa"    # rlut
        assert sfc_diag[4].name == "sw_up_toa"    # rsut
        assert sfc_diag[5].name == "sw_down_toa"  # rsdt
        assert sfc_diag[6].name == "shflx"        # hfss
        assert sfc_diag[7].name == "lhflx"        # hfls
        assert sfc_diag[8].name == "sw_down_sfc"  # land forcing
        assert sfc_diag[9].name == "lw_down_sfc"  # land forcing
        assert sfc_diag[10].name == "sw_up_toa_clr"  # rsutcs
        assert sfc_diag[11].name == "lw_up_toa_clr"  # rlutcs
        assert sfc_diag[13].name == "evap_sfc"       # evspsbl

    def test_both_producers_build_extras_from_the_shared_contract(self):
        """Assert against the symbols that RUN — the serial
        ``MPASPrimitiveEquationModel._step_jit`` and the MPI
        ``make_voronoi_mpi_step`` — that neither re-introduces a hand-written
        key list.  Checked on the AST of the ``_extras`` assignment, NOT on
        the source text: a text match is satisfied by a passing mention in a
        COMMENT (verified — a text-matching version of this test passed
        against a deliberately regressed 8-slot MPI producer)."""
        import ast
        import inspect
        import textwrap

        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel,
        )
        from legoesm.parallel.voronoi_mpi import make_voronoi_mpi_step

        for fn, tag in ((MPASPrimitiveEquationModel._step_jit,
                         "primitive_eq_mpas._step_jit"),
                        (make_voronoi_mpi_step,
                         "voronoi_mpi.make_voronoi_mpi_step")):
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            rhs = [n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "_extras"
                           for t in n.targets)]
            assert len(rhs) == 1, f"{tag}: expected one _extras assignment"
            names = {n.id for n in ast.walk(rhs[0])
                     if isinstance(n, ast.Name)}
            assert "MPAS_SFC_DIAG_EXTRA_KEYS" in names, (
                f"{tag} no longer builds sfc_diag extras from the shared "
                "contract in core.state — a hand-copied key list is exactly "
                "the drift that dropped rsutcs/rlutcs on the one-rank MPI "
                "lane.")
            strs = {n.value for n in ast.walk(rhs[0])
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            assert not strs, (
                f"{tag} hard-codes contract keys {sorted(strs)} again; every "
                "key must come from MPAS_SFC_DIAG_EXTRA_KEYS.")
            # ...and consumes the WHOLE contract: `KEYS[:5]` would satisfy the
            # two checks above while re-creating the short-tuple defect.
            assert not any(isinstance(n, ast.Subscript)
                           for n in ast.walk(rhs[0])), (
                f"{tag} slices MPAS_SFC_DIAG_EXTRA_KEYS; the producer must "
                "publish EVERY contract slot (leave one empty via "
                "MPAS_SFC_DIAG_MPI_UNPUBLISHED, never truncate).")
            # ...and the published tuple is actually built from `_extras`,
            # not from some other expression while `_extras` is computed and
            # dropped.
            concat = [n for n in ast.walk(tree)
                      if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)
                      and isinstance(n.right, ast.Name)
                      and n.right.id == "_extras"]
            assert concat, (
                f"{tag} computes _extras but never concatenates it onto the "
                "published sfc_diag tuple.")
            # ...and the concatenation is not truncated afterwards:
            # ``((base) + _extras)[:8]`` would satisfy every check above.
            for sub in (n for n in ast.walk(tree)
                        if isinstance(n, ast.Subscript)):
                assert not any(isinstance(x, ast.Name) and x.id == "_extras"
                               for x in ast.walk(sub)), (
                    f"{tag} slices a tuple built from _extras; the published "
                    "sfc_diag must carry EVERY contract slot.")

    def test_replace_preserves_cmor_diagnostics(self):
        """The HS wrapper repacks via ``_replace`` of the 4 dynamics fields
        only; every diagnostic (sw/lw net, precip, TOA trio, turb fluxes,
        downwelling pair, clear-sky pair) must survive — the invariant that
        fix relies on."""
        _pt = _tend_with_extras()
        summed = _pt._replace(dT_dt=_pt.dT_dt.replace(data=np.ones(3)))
        for _k in ("sw_net_sfc", "lw_net_sfc", "precip", "lw_up_toa",
                   "sw_up_toa", "sw_down_toa", "shflx_sfc", "lhflx_sfc",
                   "sw_down_sfc", "lw_down_sfc",
                   "sw_up_toa_clr", "lw_up_toa_clr"):
            assert getattr(summed, _k) is not None, _k
        np.testing.assert_allclose(np.asarray(summed.dT_dt.data), 1.0)

    def test_padded_merge_never_truncates(self):
        """The slot-wise keep-last-non-None merge (both producers) must pad,
        not zip-truncate, when a 3-slot held-step default meets an 8-slot
        published prev."""
        prev = tuple(range(1, 9))          # 8-slot published bundle
        new = (None, None, 30)             # held step: only precip fresh
        _n = max(len(new), len(prev))
        prev_p = prev + (None,) * (_n - len(prev))
        new_p = new + (None,) * (_n - len(new))
        merged = tuple(a if a is not None else b
                       for a, b in zip(new_p, prev_p))
        assert merged == (1, 2, 30, 4, 5, 6, 7, 8)  # radiation slots retained


# ---------------------------------------------------------------------------
# #1353: per-step interval accumulation + snapshot cell_methods honesty
# ---------------------------------------------------------------------------


class TestSfcFluxAccum:
    """``_MPASSfcFluxAccum``: the per-step flux averager the eager MPAS
    loop feeds so CMOR monthlies of diurnal fields are true interval means
    (issue #1353 — pre-fix they were 00 UTC snapshots labeled time: mean)."""

    def _mk(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        return _MPASSfcFluxAccum()

    def _field(self, v, n=4):
        import types
        return types.SimpleNamespace(data=np.full(n, float(v)))

    def test_mean_is_arithmetic_mean_per_slot(self):
        acc = self._mk()
        for v in (100.0, 200.0, 600.0):
            acc.add((None, None, None, None, self._field(v)))  # slot 4 rsut
        m = acc.mean(4)
        np.testing.assert_allclose(m, 300.0)
        assert m.dtype == np.float64

    def test_none_slots_and_short_tuples_are_safe(self):
        acc = self._mk()
        acc.add(None)                       # no diag yet
        acc.add(())                         # empty tuple
        acc.add((None, None, self._field(2.0)))       # 3-slot legacy: precip
        acc.add((None, None, self._field(4.0), self._field(240.0)))
        np.testing.assert_allclose(acc.mean(2), 3.0)   # precip: 2 samples
        np.testing.assert_allclose(acc.mean(3), 240.0)  # rlut: 1 sample
        assert acc.mean(7) is None                     # hfls never fed

    def test_reset_clears_all(self):
        acc = self._mk()
        acc.add((None, None, self._field(1.0)))
        acc.reset()
        assert acc.mean(2) is None

    def test_counts_independent_per_slot(self):
        """Radiation slots refresh less often than precip upstream; each
        slot must average over its OWN sample count."""
        acc = self._mk()
        acc.add((None, None, self._field(1.0), self._field(200.0)))
        acc.add((None, None, self._field(3.0)))        # held-radiation step
        np.testing.assert_allclose(acc.mean(2), 2.0)
        np.testing.assert_allclose(acc.mean(3), 200.0)


class TestFeedUsesIntervalMeans:
    def test_feed_prefers_accum_mean_over_snapshot(self, mesh):
        """With the per-step accumulator populated, the CMOR feed must hand
        the interval MEAN to the collector, not the last instantaneous
        ``_sfc_diag`` value — and must reset the accumulator afterwards."""
        import types
        from legoesm.driver.model_driver import (
            ModelDriver, _MPASSfcFluxAccum)

        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        acc = _MPASSfcFluxAccum()
        # Two per-step samples: precip 2e-5 then 4e-5 -> mean 3e-5.
        acc.add((None, None, _field(np.full(n, 2.0e-5))))
        acc.add((None, None, _field(np.full(n, 4.0e-5))))

        # Edge-normal wind state: zeros are fine for this assertion.
        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        fake = types.SimpleNamespace(
            diagnostics=dc,
            grid=mesh,
            _mpas_sfc_accum=acc,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0)),
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None,
            ),
            # Instantaneous end-of-interval snapshot deliberately DIFFERENT
            # from the accumulated mean.
            model=types.SimpleNamespace(
                _sfc_diag=(None, None, _field(np.full(n, 9.0e-5)))),
        )
        _as_driver(fake)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)

        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        # rtol accommodates the documented fp32 fallback of the device-side
        # sums when JAX x64 is off (CI default) — the assertion under test
        # is mean-vs-snapshot (3e-5 vs 9e-5), not bit precision.
        np.testing.assert_allclose(out["field_2d_pr"], 3.0e-5, rtol=1e-6)
        # Interval accumulator restarted for the next interval.
        assert acc.mean(2) is None

    def test_feed_hands_stress_and_prc_interval_means(self, mesh):
        """tauu/tauv/prc (slots 22-24) reach the collector as the window
        mean of their per-step samples, not the end-of-window snapshot."""
        import types
        from legoesm.driver.model_driver import (
            ModelDriver, _MPASSfcFluxAccum, _sfc_diag_slot)

        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        slots = {k: _sfc_diag_slot(k)
                 for k in ("taux_sfc", "tauy_sfc", "precip_conv_sfc")}
        width = max(slots.values()) + 1

        def _sample(vals):
            t = [None] * width
            t[2] = _field(np.full(n, 5.0e-5))
            for k, v in vals.items():
                t[slots[k]] = _field(np.full(n, v))
            return tuple(t)

        acc = _MPASSfcFluxAccum()
        acc.add(_sample({"taux_sfc": 0.1, "tauy_sfc": -0.02, "precip_conv_sfc": 1.0e-5}))
        acc.add(_sample({"taux_sfc": 0.3, "tauy_sfc": -0.04, "precip_conv_sfc": 3.0e-5}))
        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        fake = types.SimpleNamespace(
            diagnostics=dc, grid=mesh, _mpas_sfc_accum=acc,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0)),
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None),
            model=types.SimpleNamespace(_sfc_diag=_sample(
                {"taux_sfc": 9.0, "tauy_sfc": 9.0, "precip_conv_sfc": 9.0})),
        )
        _as_driver(fake)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_tauu"], 0.2, rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_tauv"], -0.03, rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_prc"], 2.0e-5, rtol=1e-6)

    def test_feed_falls_back_to_snapshot_without_accum(self, mesh):
        """No accumulator (pre-#1353 paths, non-MPAS drivers): the feed
        reads the instantaneous slots exactly as before."""
        import types
        from legoesm.driver.model_driver import ModelDriver

        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        fake = types.SimpleNamespace(
            diagnostics=dc,
            grid=mesh,
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None,
            ),
            model=types.SimpleNamespace(
                _sfc_diag=(None, None, _field(np.full(n, 9.0e-5)))),
        )
        _as_driver(fake)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_pr"], 9.0e-5, rtol=1e-9)


class TestMeanCellMethods:
    def test_state_vars_written_time_mean(self, mesh, tmp_path):
        """State and flux means retain time: mean in actual NetCDF files."""
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter

        dc, _ = _make_collector(mesh)
        dc.cf_writer = CFWriter(
            output_dir=tmp_path, experiment_id="amip",
            model_id="legoESM", ref_date="1979-01-01")

        nlat, nlon = dc._cmip_nlat, dc._cmip_nlon
        data = {
            "months": [(0, 1)],
            "field_2d_tas": np.full((1, nlat, nlon), 288.0),
            "field_2d_pr": np.full((1, nlat, nlon), 3.0e-5),
        }
        dc._write_cmip_data(data)

        tas_files = sorted(tmp_path.rglob("tas_*.nc"))
        pr_files = sorted(tmp_path.rglob("pr_*.nc"))
        assert tas_files and pr_files
        # The producer supplies the TIME clause; the writer keeps the
        # table's AREA clause (Amon tas/pr are "area: time: mean"), so the
        # honesty override must not silently drop "area:".
        with xr.open_dataset(tas_files[0]) as ds:
            assert (ds["tas"].attrs["cell_methods"]
                    == "area: time: mean")
            assert "aliased" not in ds["tas"].attrs.get("comment", "")
        with xr.open_dataset(pr_files[0]) as ds:
            assert ds["pr"].attrs["cell_methods"] == "area: time: mean"
            assert "comment" not in ds["pr"].attrs

    def test_default_none_keeps_table_cell_methods(self, mesh, tmp_path):
        """The shared writer keeps mean semantics for segment means too."""
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter

        dc, _ = _make_collector(mesh)
        dc.cf_writer = CFWriter(
            output_dir=tmp_path, experiment_id="amip",
            model_id="legoESM", ref_date="1979-01-01")
        assert not hasattr(dc, "cmip_snapshot_vars")

        nlat, nlon = dc._cmip_nlat, dc._cmip_nlon
        data = {
            "months": [(0, 1)],
            "field_2d_tas": np.full((1, nlat, nlon), 288.0),
        }
        dc._write_cmip_data(data)
        tas_files = sorted(tmp_path.rglob("tas_*.nc"))
        assert tas_files
        with xr.open_dataset(tas_files[0]) as ds:
            # The official Amon entry, untouched: "area: time: mean".
            assert ds["tas"].attrs["cell_methods"] == "area: time: mean"


class TestHeldRadiationContract:
    """Codex-1 finding 7: model the PRODUCTION held-slot contract — the
    element-wise merge keeps the last radiation value present on every
    step's tuple, so per-step sampling of the held value is the correct
    zero-order-hold discrete time mean."""

    def _field(self, v, n=4):
        import types
        return types.SimpleNamespace(data=np.full(n, float(v)))

    def test_held_value_every_step_gives_zoh_time_mean(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum()
        # Radiation cadence 2: values refresh at steps 0,2 and are HELD
        # (present, unchanged) at steps 1,3 — the merged tuple always
        # carries the slot (production merge keeps last non-None).
        for v in (200.0, 200.0, 260.0, 260.0):
            acc.add((None, None, None, self._field(v)))
        np.testing.assert_allclose(acc.mean(3), 230.0)  # ZOH time mean

    def test_fp32_source_accumulates_in_float64(self):
        import types
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum()
        x32 = types.SimpleNamespace(
            data=np.full(4, 340.25, dtype=np.float32))
        for _ in range(3):
            acc.add((None, None, x32))
        m = acc.mean(2)
        assert m.dtype == np.float64
        np.testing.assert_allclose(m, np.float64(np.float32(340.25)))


class TestFluxMidpointBinning:
    """Codex-1 finding 1: interval-mean flux fields are calendar-binned at
    the interval MIDPOINT, so January's last daily mean ([30,31]) stays in
    January while the co-fed state snapshot (at day 31.0 = Feb 1 00 UTC)
    bins to February."""

    def test_month_boundary_split(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        fed = dc.feed_cmip_accumulators_native(
            31.0,                       # Feb 1 00 UTC endpoint
            **f,
            precip=np.full(n, 3.0e-5),  # interval MEAN over [30, 31]
            flux_interval_days=1.0,
        )
        assert fed
        keys_2d = dc._spatial_monthly._data_2d
        jan, feb = (0, 1), (0, 2)
        assert "pr" in keys_2d.get(jan, {}), "flux mean must bin to January"
        assert "pr" not in keys_2d.get(feb, {})
        assert "tas" in keys_2d.get(feb, {}), "state snapshot bins to February"
        assert "tas" not in keys_2d.get(jan, {})

    def test_interior_day_same_bucket_single_commit(self, mesh):
        """Away from month boundaries the split is a no-op: one bucket,
        and the per-bucket call count stays at the legacy one-add_2d-per-
        feed (the _same_bin collapse)."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            15.0, **f, precip=np.full(n, 3.0e-5), flux_interval_days=1.0)
        keys_2d = dc._spatial_monthly._data_2d
        jan = (0, 1)
        assert "pr" in keys_2d.get(jan, {}) and "tas" in keys_2d.get(jan, {})
        assert dc._spatial_monthly._call_counts[jan] == 2  # one 2d + one 3d

    def test_no_interval_means_endpoint_binning_unchanged(self, mesh):
        """flux_interval_days=None (instantaneous fallback / legacy
        callers): everything bins at the endpoint exactly as before."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            31.0, **f, precip=np.full(n, 3.0e-5))
        keys_2d = dc._spatial_monthly._data_2d
        feb = (0, 2)
        assert "pr" in keys_2d.get(feb, {}) and "tas" in keys_2d.get(feb, {})
        assert (0, 1) not in keys_2d


class TestRound3:
    """Codex-2 round: year-boundary binning, checkpoint round-trip of the
    partial interval, wallclock day-table attr parity, daily-bucket
    midpoint binning, multi-day-cadence fallback."""

    def test_year_boundary_flux_binning(self, mesh):
        """Endpoint day 365.0 = Jan 1 of year 1; the [364,365] flux mean
        must stay in YEAR 0 December."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            365.0, **f, precip=np.full(n, 3.0e-5), flux_interval_days=1.0)
        keys_2d = dc._spatial_monthly._data_2d
        dec_y0, jan_y1 = (0, 12), (1, 1)
        assert "pr" in keys_2d.get(dec_y0, {})
        assert "pr" not in keys_2d.get(jan_y1, {})
        assert "tas" in keys_2d.get(jan_y1, {})

    def test_daily_pr_bins_to_covered_day(self, mesh):
        """Interior day: the [14,15] pr mean lands in the day-15 daily
        bucket (doy 15), NOT the endpoint day-16 bucket (codex-2 finding
        7 — a month-level collapse had re-introduced the one-day lag)."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            15.0, **f, precip=np.full(n, 3.0e-5), flux_interval_days=1.0)
        daily = dc._spatial_daily._data
        assert "pr" in daily.get((0, 15), {}), "pr must bin to covered day"
        assert "pr" not in daily.get((0, 16), {})
        assert "tas" in daily.get((0, 16), {})  # snapshot at endpoint

    def test_multiday_cadence_no_midpoint_requested(self):
        """Driver-side gate: cadences > 1 day never request midpoint
        binning (they can straddle months) — enforced by the driver
        passing flux_interval_days=None; here we assert the feed treats
        None as endpoint semantics (legacy)."""
        # Covered structurally by
        # TestFluxMidpointBinning.test_no_interval_means_endpoint_binning
        # _unchanged; this test pins the DRIVER gate expression.
        import inspect
        from legoesm.driver import model_driver
        # The gate lives in _mpas_cmip_native_kwargs, the field-building
        # helper _feed_mpas_cmip_accumulators delegates to (and which the
        # multi-rank gather path shares) — inspect the symbol that RUNS.
        src = inspect.getsource(
            model_driver.ModelDriver._mpas_cmip_native_kwargs)
        assert "_win_days <= 1.0" in src and "round(_per_day)" in src, (
            "driver must gate flux_interval_days to windows that divide "
            "the day evenly (derived from the integer step count)")

    def test_accum_checkpoint_roundtrip(self):
        """dump() -> (npz-like dict) -> restore() resumes the partial
        interval: counts and means continue exactly."""
        import types
        from legoesm.driver.model_driver import _MPASSfcFluxAccum

        def _field(v, n=4):
            return types.SimpleNamespace(data=np.full(n, float(v)))

        acc = _MPASSfcFluxAccum()
        acc.add((None, None, _field(2.0e-5), _field(240.0)))
        acc.add((None, None, _field(4.0e-5)))
        payload = acc.dump()
        assert set(payload) == {"cmor_fluxsum_2", "cmor_fluxcnt_2",
                                "cmor_fluxsum_3", "cmor_fluxcnt_3",
                                "cmor_fluxsteps", "cmor_fluxexpected",
                                "cmor_fluxday0", "cmor_fluxdt_s"}

        acc2 = _MPASSfcFluxAccum()
        staged = dict(payload)
        n_res = acc2.restore(staged)
        assert n_res == 2 and not staged      # keys popped
        acc2.add((None, None, _field(6.0e-5)))  # post-restart sample
        np.testing.assert_allclose(acc2.mean(2), 4.0e-5)  # (2+4+6)/3
        np.testing.assert_allclose(acc2.mean(3), 240.0)

    def test_empty_accum_dumps_nothing(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        assert _MPASSfcFluxAccum().dump() == {}

    def test_wallclock_daily_write_carries_hourly_extreme_attrs(self, mesh):
        """finalize_cmip_daily (the wallclock-exit path) must pass the same
        per-var honesty overrides as the end-of-run writer (codex-2
        finding 4)."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            15.0, **f, precip=np.full(n, 3.0e-5), flux_interval_days=1.0)

        dc.feed_daily_extremes_native(15.0, tas=f["T"][:, -1])
        calls = {}

        class _W:
            def write_daily(self, data, lat, lon, extra_attrs_by_var=None):
                calls["extra"] = extra_attrs_by_var
                return []
        dc.cf_writer = _W()
        dc.finalize_cmip_daily(current_day=16.0)
        assert calls["extra"] is not None
        assert "tas" not in calls["extra"]
        assert "tasmax" in calls["extra"]
        assert "pr" not in calls["extra"]     # true interval mean

    def test_extreme_attrs_none_without_hourly_samples(self, mesh):
        dc, _ = _make_collector(mesh)
        assert dc._daily_extreme_attrs() is None

    def test_accum_roundtrip_through_npz(self, tmp_path):
        """The payload must survive an actual np.savez/np.load cycle (the
        real checkpoint medium): counts come back as 0-d int arrays."""
        import types
        from legoesm.driver.model_driver import _MPASSfcFluxAccum

        def _field(v, n=4):
            return types.SimpleNamespace(data=np.full(n, float(v)))

        acc = _MPASSfcFluxAccum()
        acc.add((None, None, _field(2.0), _field(240.0)))
        acc.add((None, None, _field(4.0)))
        fn = tmp_path / "ckpt.npz"
        np.savez(fn, **acc.dump())
        with np.load(fn) as z:
            staged = {k: np.asarray(z[k]) for k in z.files}
        acc2 = _MPASSfcFluxAccum()
        assert acc2.restore(staged) == 2 and not staged
        acc2.add((None, None, _field(6.0)))
        np.testing.assert_allclose(acc2.mean(2), 4.0)
        np.testing.assert_allclose(acc2.mean(3), 240.0)


class TestRound4:
    """Codex-3: absolute-step diag phase, fail-loud restore, negative epoch."""

    def test_diag_trigger_uses_absolute_step(self):
        """A restart chain must keep ONE global diagnostic phase, else a
        restored partial flux interval is completed at a fresh job-local
        multiple (codex-3 HIGH).  Pin the absolute-step expression in the
        MPAS loop."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver._run_column)
        assert "(DIAG_PHASE + step + 1) % DIAG_INTERVAL == 0" in src, (
            "MPAS diagnostics must trigger on the phased step index")
        assert ("DIAG_PHASE = start_step if cfg.output.diag_days > 0 else 0"
                in src), (
            "periodic cadences phase on start_step; the once-at-the-end "
            "sentinel stays job-local (cfg.days is per-link on this lane)")

    def test_absolute_phase_completes_restored_interval(self):
        """Behavioural form of the same rule: with DIAG_INTERVAL=4 and a
        restart at absolute step 2, the first feed must come after 2 more
        steps (completing the interval), not after 4."""
        DIAG = 4
        start_step = 2
        fired = [s for s in range(4) if (start_step + s + 1) % DIAG == 0]
        assert fired[0] == 1, "first feed completes the partial interval"
        legacy = [s for s in range(4) if (s + 1) % DIAG == 0]
        assert legacy[0] == 3, "legacy job-local phase would restart the clock"

    def test_restore_rejects_half_pair(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum()
        with pytest.raises(ValueError, match="incomplete"):
            acc.restore({"cmor_fluxsum_2": np.zeros(4)})
        with pytest.raises(ValueError, match="incomplete"):
            acc.restore({"cmor_fluxcnt_3": np.int64(5)})

    def test_restore_rejects_nonpositive_count(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        with pytest.raises(ValueError, match="non-positive"):
            _MPASSfcFluxAccum().restore(
                {"cmor_fluxsum_2": np.zeros(4),
                 "cmor_fluxcnt_2": np.int64(0)})

    def test_checkpoint_key_whitelist_matches_dump(self):
        import types
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum()
        for i in _MPASSfcFluxAccum.SLOTS:
            tup = tuple(
                types.SimpleNamespace(data=np.ones(3)) if j == i else None
                for j in range(i + 1))
            acc.add(tup)
        assert set(acc.dump()) == set(_MPASSfcFluxAccum.checkpoint_keys())

    def test_negative_epoch_flux_binning(self, mesh):
        """Negative simulation days (pre-epoch runs) must bin consistently
        instead of clamping to day 0 (codex-3 LOW)."""
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            -364.0, **f, precip=np.full(n, 3.0e-5), flux_interval_days=1.0)
        keys = dc._spatial_monthly._data_2d
        # Endpoint -364.0 -> (year -1, doy 2); midpoint -364.5 -> (year -1,
        # doy 1.5): same January bucket of year -1.  The pre-fix clamp sent
        # the flux mean to day 0 == (year 0, January) instead.
        assert (-1, 1) in keys, keys
        assert "pr" in keys[(-1, 1)]
        assert (0, 1) not in keys, "clamped to the epoch bucket"

    def test_load_clears_live_accumulator_before_staging(self):
        """Codex-4: a reused driver's LIVE accumulator must not survive a
        checkpoint load — save_checkpoint prefers the live one, so a stale
        partial interval would overwrite the payload just loaded."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver.load_checkpoint)
        assert "self._mpas_sfc_accum = None" in src, (
            "MPAS checkpoint load must drop the live flux accumulator")

    def test_save_prefers_live_then_staged(self):
        """Save path contract: live accumulator WITH samples wins; else the
        staged payload is forwarded (load -> save without a run)."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver.save_checkpoint)
        assert "_facc.has_samples()" in src
        assert 'k.startswith("cmor_flux")' in src

    def test_feed_off_run_drops_staged_partial_interval(self):
        """Codex-5: a feed-OFF link (multi-rank / CMOR off) that loads a
        staged partial interval must DROP it — forwarding those sums would
        let a later feed-ON link resume samples that skip this link's
        steps, producing a wrong interval mean."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver._run_column)
        assert "DROPPED a partial diag" in src, (
            "feed-off runs must drop (and log) staged cmor_flux* payloads")
        # The drop must be in the else-branch of the accumulator build,
        # i.e. reachable only when the feed is off.
        idx_build = src.index("if self._mpas_cmip_feed_on else None")
        idx_drop = src.index("DROPPED a partial diag")
        assert idx_drop > idx_build


class TestPartialWindowGate:
    """Codex-6: the first SHORT window after an off-cadence restart or a
    feed-off gap must not publish a partial mean labeled as a full
    interval — the flux fields are withheld for that window."""

    def _field(self, v, n=4):
        import types
        return types.SimpleNamespace(data=np.full(n, float(v)))

    def test_is_complete_tracks_step_count(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=3)
        acc.add((None, None, self._field(1.0)))
        assert not acc.is_complete()
        acc.add((None, None, self._field(2.0)))
        acc.add((None, None, self._field(3.0)))
        assert acc.is_complete()
        acc.reset()
        assert acc._steps == 0

    def test_steps_count_even_without_exports(self):
        """A step whose physics exported nothing still consumed model time."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=2)
        acc.add(None)
        assert not acc.is_complete()
        acc.add(None)
        assert acc.is_complete()

    def test_expected_zero_disables_gate(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum()
        acc.add((None, None, self._field(1.0)))
        assert acc.is_complete()

    def test_steps_survive_checkpoint_roundtrip(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=4)
        acc.add((None, None, self._field(2.0)))
        acc.add((None, None, self._field(4.0)))
        payload = acc.dump()
        assert "cmor_fluxsteps" in payload
        acc2 = _MPASSfcFluxAccum(expected_steps=4)
        acc2.restore(dict(payload))
        assert not acc2.is_complete()          # 2 of 4 so far
        acc2.add((None, None, self._field(6.0)))
        acc2.add((None, None, self._field(8.0)))
        assert acc2.is_complete()              # whole window, across links
        np.testing.assert_allclose(acc2.mean(2), 5.0)

    def test_restore_without_steps_key_raises(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        with pytest.raises(ValueError, match="cmor_fluxsteps"):
            _MPASSfcFluxAccum(expected_steps=4).restore(
                {"cmor_fluxsum_2": np.zeros(4),
                 "cmor_fluxcnt_2": np.int64(2)})

    def test_feed_withholds_flux_on_partial_window(self, mesh):
        """Partial window: pr must be ABSENT (not the accumulated partial
        mean, and not the instantaneous fallback either)."""
        import types
        from legoesm.driver.model_driver import (
            ModelDriver, _MPASSfcFluxAccum)

        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        acc = _MPASSfcFluxAccum(expected_steps=4)     # window needs 4 steps
        acc.add((None, None, _field(np.full(n, 2.0e-5))))
        acc.add((None, None, _field(np.full(n, 4.0e-5))))   # only 2 seen

        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        fake = types.SimpleNamespace(
            diagnostics=dc, grid=mesh, _mpas_sfc_accum=acc,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0),
                dycore=types.SimpleNamespace(dt=21600.0)),   # 4 steps = 1 d
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None),
            model=types.SimpleNamespace(
                _sfc_diag=(None, None, _field(np.full(n, 9.0e-5)))),
        )
        _as_driver(fake)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert "field_2d_pr" not in out, "partial-window flux must be withheld"
        assert "field_2d_tas" in out, "state snapshots still feed"
        assert acc.mean(2) is None                    # reset for next window

    def test_feed_publishes_complete_window(self, mesh):
        import types
        from legoesm.driver.model_driver import (
            ModelDriver, _MPASSfcFluxAccum)

        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        acc = _MPASSfcFluxAccum(expected_steps=2)
        acc.add((None, None, _field(np.full(n, 2.0e-5))))
        acc.add((None, None, _field(np.full(n, 4.0e-5))))

        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        fake = types.SimpleNamespace(
            diagnostics=dc, grid=mesh, _mpas_sfc_accum=acc,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0),
                dycore=types.SimpleNamespace(dt=43200.0)),   # 2 steps = 1 d
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None),
            model=types.SimpleNamespace(
                _sfc_diag=(None, None, _field(np.full(n, 9.0e-5)))),
        )
        _as_driver(fake)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_pr"], 3.0e-5, rtol=1e-6)


class TestWindowIdentity:
    """Codex-7: a resumed window must be DISCARDED when its identity does
    not match this run (cadence changed, or the calendar was rebased), and
    completion is EXACT (an overlong window is not 'complete')."""

    def _field(self, v, n=4):
        import types
        return types.SimpleNamespace(data=np.full(n, float(v)))

    def _payload(self, expected, steps, day0):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=expected,
                                window_start_day=day0, dt_s=10800.0)
        for _ in range(steps):
            acc.add((None, None, self._field(2.0)))
        return acc.dump()

    def test_overlong_window_is_not_complete(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=6)
        for _ in range(10):
            acc.add((None, None, self._field(1.0)))
        assert not acc.is_complete(), "overlong window must not publish"

    def test_cadence_change_discards_payload(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        staged = self._payload(expected=6, steps=4, day0=10.0)
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=10.5,
                                dt_s=10800.0)
        assert acc.restore(dict(staged), resume_day=10.5, dt_s=10800.0) == 0
        assert not acc.has_samples()

    def test_calendar_rebase_discards_payload(self):
        """--restart-start-day moves the epoch: the carried window would
        continue at day 10.5 but the run resumes at day 100."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        staged = self._payload(expected=6, steps=4, day0=10.0)
        acc = _MPASSfcFluxAccum(expected_steps=6, window_start_day=100.0,
                                dt_s=10800.0)
        assert acc.restore(dict(staged), resume_day=100.0,
                           dt_s=10800.0) == 0
        assert not acc.has_samples()

    def test_contiguous_resume_is_accepted(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        dt = 10800.0                       # 3 h steps, 8 per day
        staged = self._payload(expected=8, steps=3, day0=10.0)
        resume = 10.0 + 3 * dt / 86400.0
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=resume,
                                dt_s=dt)
        assert acc.restore(dict(staged), resume_day=resume, dt_s=dt) == 1
        assert acc._steps == 3 and acc.window_start_day == 10.0
        for _ in range(5):
            acc.add((None, None, self._field(2.0)))
        assert acc.is_complete()           # 8 steps == one full day

    def test_full_window_with_every_energy_slot_fed_is_ready(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=0.0,
                                dt_s=10800.0)
        for _ in range(8):
            acc.add(tuple(self._field(1.0) for _ in range(8)))
        assert acc.window_ready(acc.ENERGY_SLOTS)
        acc.add(tuple(self._field(1.0) for _ in range(8)))   # overlong
        assert not acc.window_ready(acc.ENERGY_SLOTS)

    def test_step_without_energy_exports_is_not_ready(self):
        """One step where the physics exported no energy slot: every slot
        has 7 samples over an 8-step window -- equal counts, but a mean over
        a short window, so ``window_ready`` must refuse (#1902)."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=0.0,
                                dt_s=10800.0)
        acc.add(None)
        for _ in range(7):
            acc.add(tuple(self._field(1.0) for _ in range(8)))
        assert acc.is_complete()
        assert not acc.window_ready(acc.ENERGY_SLOTS)

    def test_legacy_checkpoint_leaves_new_slots_short_and_not_ready(self):
        """A checkpoint written before slots 0/1 existed restores slot 2 with
        the pre-restart count; slots 0/1 then see only the remainder.  The
        window completes (step count matches) but the energy slots are NOT
        interval means over it -- ``window_ready`` must refuse (#1354)."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        dt = 10800.0
        staged = self._payload(expected=8, steps=3, day0=10.0)   # slot 2 only
        resume = 10.0 + 3 * dt / 86400.0
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=resume,
                                dt_s=dt)
        assert acc.restore(dict(staged), resume_day=resume, dt_s=dt) == 1
        for _ in range(5):
            acc.add((self._field(1.0), self._field(1.0), self._field(2.0)))
        assert acc.is_complete()
        assert acc.mean(0) is not None and acc.mean(2) is not None
        assert acc.window_ready((2,))
        assert not acc.window_ready((0, 1, 2)), (
            "slots 0/1 cover 5 of 8 steps; must not be stamped interval mean")

    def test_staged_keys_always_popped_on_discard(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        staged = self._payload(expected=6, steps=4, day0=10.0)
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=10.5,
                                dt_s=10800.0)
        acc.restore(staged, resume_day=10.5, dt_s=10800.0)
        assert not [k for k in staged if k.startswith("cmor_flux")], (
            "a discarded payload must not be left staged for re-save")

    def test_reset_rolls_window_origin(self):
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        acc = _MPASSfcFluxAccum(expected_steps=4, window_start_day=1.0)
        acc.add((None, None, self._field(1.0)))
        acc.reset(window_start_day=2.0)
        assert acc.window_start_day == 2.0 and acc._steps == 0

    def test_dt_change_discards_payload(self):
        """Codex-8: same step count, different dt = different duration."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        staged = self._payload(expected=8, steps=3, day0=10.0)  # dt 10800
        resume = 10.0 + 3 * 10800.0 / 86400.0
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=resume,
                                dt_s=10700.0)
        assert acc.restore(dict(staged), resume_day=resume,
                           dt_s=10700.0) == 0

    def test_missing_identity_key_discards_payload(self):
        """A payload without full identity cannot be validated → discard."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        staged = self._payload(expected=8, steps=3, day0=10.0)
        del staged["cmor_fluxdt_s"]
        acc = _MPASSfcFluxAccum(expected_steps=8, window_start_day=10.375,
                                dt_s=10800.0)
        assert acc.restore(staged, resume_day=10.375, dt_s=10800.0) == 0
        assert not [k for k in staged if k.startswith("cmor_flux")]

    def test_small_rebase_no_longer_slips_through(self):
        """A sub-step calendar rebase must be caught (was accepted under the
        old half-step tolerance)."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum
        dt = 3600.0
        staged = self._payload(expected=24, steps=1, day0=10.0)
        # helper builds at dt=10800; rebuild at dt=3600 for this check
        from legoesm.driver.model_driver import _MPASSfcFluxAccum as A
        src = A(expected_steps=24, window_start_day=10.0, dt_s=dt)
        src.add((None, None, self._field(1.0)))
        staged = src.dump()
        contiguous = 10.0 + dt / 86400.0
        acc = A(expected_steps=24, window_start_day=contiguous, dt_s=dt)
        # 100 s rebase — under the old 0.5*dt slack this was accepted
        assert acc.restore(dict(staged),
                           resume_day=contiguous + 100.0 / 86400.0,
                           dt_s=dt) == 0
        assert acc.restore(dict(staged), resume_day=contiguous, dt_s=dt) == 1


class TestBinningPhaseGate:
    def test_driver_requires_on_grid_window_phase(self):
        """Codex-8: midpoint binning also needs the window to sit ON the
        1/N-day grid, else it can straddle midnight/month boundaries."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver._mpas_cmip_native_kwargs)
        assert "_phase" in src and "round(_phase)" in src


class TestFluxPhaseTolerance:
    """Flux interval binning retains an absolute day tolerance."""


    def test_phase_tolerance_is_absolute_in_days(self):
        """A relative phase tolerance would admit an off-grid window by ~an
        hour after a century; the gate must use an absolute day tolerance."""
        import inspect
        from legoesm.driver.model_driver import ModelDriver
        src = inspect.getsource(ModelDriver._mpas_cmip_native_kwargs)
        assert "_phase_err_days" in src and "1e-9" in src
        # And the arithmetic itself: an off-grid 1-day window at day 36500
        # must be rejected.
        day, win = 36500.0 + 3154.0 / 86400.0, 1.0
        phase = day / win
        assert abs(phase - round(phase)) * win >= 1e-9


# ---------------------------------------------------------------------------
# #843 lean-lane port: cloud CMOR trio (clt / clwvi / clivi) + clear-sky pair
# ---------------------------------------------------------------------------


def _cloud_collector(mesh):
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    return _make_collector(
        mesh, cloud_config=build_cloud_config("sundqvist",
                                              convective_cloud=False))


class TestCloudCmorFeed:
    """clwvi/clivi/clt derived by ``feed_cmip_accumulators_native`` from the
    cloud tracers: the RADIATIVE water path (grid-mean lwp/iwp as fed to the
    cloud optics, incl. the cf*q_c_diagnostic floor) and the max-random
    stratiform total cover."""

    def test_explicit_condensate_paths_exact(self, mesh):
        """Synthetic column with a bone-dry RH (cf=0 -> no diagnostic floor)
        and uniform explicit q_c/q_i: the radiative path reduces EXACTLY to
        the prognostic column integral sum(q * dp / g) = q * p_s / g."""
        from legoesm import constants

        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        q_c = np.full((n, NLEV), 2.0e-4)
        q_i = np.full((n, NLEV), 1.0e-4)
        # RH ~ 0 everywhere -> sundqvist cf = 0 -> floor contributes nothing.
        q_v = np.full((n, NLEV), 1.0e-10)
        fed = dc.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=q_v, q_c=q_c, q_i=q_i)
        assert fed is True
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        p_s = 1.0e5
        # dsigma sums to 1 -> sum(dp) = p_s exactly (pure-sigma collector).
        expect_clivi = 1.0e-4 * p_s / constants.g
        expect_clwvi = 3.0e-4 * p_s / constants.g
        # rtol is float32-safe: the path integral runs through JAX float32
        # reductions under the default precision policy (observed rel err
        # ~1.5e-9 at x64, ~1e-7 at float32); this is a SEMANTIC mass-path
        # test, not a bit-precision contract.
        np.testing.assert_allclose(out["field_2d_clivi"], expect_clivi,
                                   rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_clwvi"], expect_clwvi,
                                   rtol=1e-6)
        # cf=0 everywhere -> clt = 0 (max-random of a clear column).
        np.testing.assert_allclose(out["field_2d_clt"], 0.0, atol=1e-9)

    def test_paths_are_mass_not_optics_thinned(self, mesh):
        """clwvi/clivi are a MASS content (CMIP6
        ``atmosphere_mass_content_of_cloud_condensed_water``), so the
        cloud-OPTICS sub-grid inhomogeneity and partial-coverage factors —
        which ``compute_cloud_properties`` applies to lwp/iwp before
        returning them — must NOT thin the published path.  With chi = 0.4
        and two_column coverage on the collector's cloud config the answer
        must stay the same exact column integral as
        ``test_explicit_condensate_paths_exact``."""
        from legoesm.atmosphere.physics.clouds.config import build_cloud_config

        thinned = build_cloud_config(
            "sundqvist", convective_cloud=False)._replace(
                cloud_optics_inhomogeneity="constant",
                cloud_inhomogeneity_factor=0.4,
                cloud_partial_coverage_optics="two_column")
        dc, sigma_full = _make_collector(mesh, cloud_config=thinned)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            day=15.0, **f,
            q_v=np.full((n, NLEV), 1.0e-10),
            q_c=np.full((n, NLEV), 2.0e-4),
            q_i=np.full((n, NLEV), 1.0e-4))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        # float32-safe rtol; see test_explicit_condensate_paths_exact.
        np.testing.assert_allclose(
            out["field_2d_clivi"], 1.0e-4 * 1.0e5 / constants.g, rtol=1e-6)
        np.testing.assert_allclose(
            out["field_2d_clwvi"], 3.0e-4 * 1.0e5 / constants.g, rtol=1e-6)

    def test_paths_are_mass_not_icon_reff_capped(self, mesh):
        """The ICON radius option (``r_eff_scheme="icon_nwp"``) lowers the
        RADIATIVE water where ICON's set_max_reff caps the radius (here
        cf = 0, so ICON's in-cloud constant number is 0 and the radius sits
        at the cap); the published mass path must not see that factor."""
        from legoesm.atmosphere.physics.clouds.config import build_cloud_config

        icon = build_cloud_config(
            "sundqvist", convective_cloud=False, r_eff_scheme="icon_nwp")
        dc, sigma_full = _make_collector(mesh, cloud_config=icon)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            day=15.0, **f,
            q_v=np.full((n, NLEV), 1.0e-10),
            q_c=np.full((n, NLEV), 2.0e-4),
            q_i=np.full((n, NLEV), 1.0e-4))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(
            out["field_2d_clivi"], 1.0e-4 * 1.0e5 / constants.g, rtol=1e-6)
        np.testing.assert_allclose(
            out["field_2d_clwvi"], 3.0e-4 * 1.0e5 / constants.g, rtol=1e-6)

    def test_water_path_note_written_without_snapshot_vars(self, mesh):
        """The "WHICH water path" note is a SEMANTICS statement, not a
        sampling one: a sub-daily MPAS cadence sets no ``cmip_snapshot_vars``
        and must still carry it.  The cube lane (prognostic clwvi, flag never
        set) must not."""
        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=np.full((n, NLEV), 1.0e-10),
            q_c=np.full((n, NLEV), 2.0e-4))
        assert dc._cloud_paths_radiative is True

        captured = {}

        class _W:
            def write_field(self, *, var_name, extra_attrs=None, **kw):
                captured[var_name] = extra_attrs

            def __getattr__(self, _name):     # any other writer call: no-op
                return lambda *a, **k: None

        dc.cf_writer = _W()
        dc._write_cmip_data(
            {"months": [(0, 1)],
             "field_2d_clwvi": [np.zeros((dc._cmip_nlat, dc._cmip_nlon))],
             "field_2d_clivi": [np.zeros((dc._cmip_nlat, dc._cmip_nlon))],
             "field_2d_rsut": [np.zeros((dc._cmip_nlat, dc._cmip_nlon))]})
        for name in ("clwvi", "clivi"):
            assert "snow/graupel are excluded" in captured[name]["comment"]
        _c = captured["clwvi"]["comment"]
        assert "DIAGNOSTIC condensed-water path" in _c
        # It must disclose all three ways a reader would misread it: it is
        # not the prognostic mass (the floor is included), not an optical
        # path (the optics thinning is excluded), and not a record of what
        # radiation actually solved with (stratiform-only, no CLUBB cf).
        assert "NOT the prognostic condensed water mass" in _c
        assert "not an optical path" in _c
        assert "NOT necessarily what the radiation solved with" in _c
        assert captured["rsut"] is None      # untouched fields keep table attrs

        zeros = [np.zeros((dc._cmip_nlat, dc._cmip_nlon))]
        paths = {"months": [(0, 1)],
                 "field_2d_clwvi": zeros, "field_2d_clivi": zeros}
        for native in (True, False):         # native feed, collect() lanes
            dc._cloud_paths_radiative = native
            dc.snow_in_radiation = True
            dc._write_cmip_data(paths)
            for name in ("clwvi", "clivi"):
                note = captured[name]["comment"]
                assert "Includes the full grid-mean column mass of the snow" in note
                assert "snow/graupel are excluded" not in note
        dc.snow_in_radiation = False
        dc._write_cmip_data(paths)
        assert captured["clivi"] is None and captured["clwvi"] is None

    def test_radiative_floor_visible_with_zero_prognostic_condensate(
            self, mesh):
        """THE radiative-path property: a saturated column with ZERO
        prognostic condensate still has a positive water path (the
        cf*q_c_diagnostic in-cloud floor the radiation actually saw) and a
        positive cloud cover.  The prognostic-only definition would report
        exactly 0 here."""
        from legoesm.thermo import saturation_mixing_ratio

        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        # RH = 0.97 > rh_crit on every layer, via the shared saturation
        # helper on the collector's own p_full (no re-derived Tetens).
        p_full = np.asarray(dc._p_full(f["p_s"]))
        q_sat = np.asarray(saturation_mixing_ratio(
            np.asarray(f["T"], dtype=np.float64), p_full))
        q_v = 0.97 * q_sat
        q_c = np.zeros((n, NLEV))
        dc.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=q_v, q_c=q_c, q_i=None)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert np.all(out["field_2d_clwvi"] > 0.0), (
            "radiative clwvi must include the diagnostic condensate floor")
        assert np.all(out["field_2d_clt"] > 0.0)
        # The native clt is exactly 100 here; the 10-degree CMOR regrid's
        # weight round-off lifts 103 of 648 cells to 100 + 2.8e-14 (job
        # 10330692), so the bound allows round-off only.
        assert np.all(out["field_2d_clt"] <= 100.0 + 1e-9)

    def test_clt_bounds_and_units_percent(self, mesh):
        """clt is in CMIP % units: a fully saturated column -> ~100, and
        always within [0, 100]."""
        from legoesm.thermo import saturation_mixing_ratio

        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        p_full = np.asarray(dc._p_full(f["p_s"]))
        q_sat = np.asarray(saturation_mixing_ratio(
            np.asarray(f["T"], dtype=np.float64), p_full))
        dc.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=1.0 * q_sat, q_c=np.zeros((n, NLEV)))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_clt"], 100.0, atol=1e-6)

    def test_no_cloud_fields_without_q_c_or_cloud_config(self, mesh):
        """Default feed (no q_c) and a cloud-config-less collector both emit
        NO cloud fields — the byte-identical-off contract."""
        from legoesm.thermo import saturation_mixing_ratio

        # (a) cloud config present, q_c absent.
        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        dc.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=np.full((f["p_s"].shape[0], NLEV), 1e-3))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        for k in ("clt", "clwvi", "clivi"):
            assert f"field_2d_{k}" not in out
        # (b) q_c present, collector has no cloud config (cloud_scheme none).
        dc2, _ = _make_collector(mesh)
        n = f["p_s"].shape[0]
        p_full = np.asarray(dc2._p_full(f["p_s"]))
        q_sat = np.asarray(saturation_mixing_ratio(
            np.asarray(f["T"], dtype=np.float64), p_full))
        dc2.feed_cmip_accumulators_native(
            day=15.0, **f, q_v=0.9 * q_sat,
            q_c=np.full((n, NLEV), 1e-4))
        out2 = dc2._spatial_monthly.finalize(min_sample_fraction=0)
        for k in ("clt", "clwvi", "clivi"):
            assert f"field_2d_{k}" not in out2

    def test_bad_q_c_shape_raises_and_commits_nothing(self, mesh):
        dc, sigma_full = _cloud_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        with pytest.raises(ValueError, match="q_c"):
            dc.feed_cmip_accumulators_native(
                day=15.0, **f, q_v=np.full((n, NLEV), 1e-3),
                q_c=np.full(n, 1e-4))     # (n,) not (n, nlev)
        assert dc._spatial_monthly._max_count_ever == 0


class TestClearSkyDriverFeed:
    """The driver glue (`_feed_mpas_cmip_accumulators`): slots 10/11 ->
    rsutcs/rlutcs, cloud tracers -> clt/clwvi/clivi — all gated by
    ``config.output.clear_sky_diag`` (default OFF = byte-identical feed)."""

    def _fake(self, mesh, dc, clear_sky_on, with_cs_slots):
        import types

        _, sigma_full = None, None
        sigma_full = np.linspace(0.05, 0.98, NLEV)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        sfc = [None] * 12
        sfc[2] = _field(np.full(n, 2.0e-5))       # precip
        sfc[4] = _field(np.full(n, 99.0))         # rsut
        sfc[3] = _field(np.full(n, 238.0))        # rlut
        if with_cs_slots:
            sfc[10] = _field(np.full(n, 77.0))    # rsutcs
            sfc[11] = _field(np.full(n, 262.0))   # rlutcs
        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        q_v = np.full((n, NLEV), 5.0e-3)
        q_c = np.full((n, NLEV), 2.0e-4)
        q_i = np.full((n, NLEV), 1.0e-4)
        return _as_driver(types.SimpleNamespace(
            diagnostics=dc,
            grid=mesh,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(clear_sky_diag=clear_sky_on)),
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), v=None,
                tracers={"q_v": _field(q_v), "q_c": _field(q_c),
                         "q_i": _field(q_i)},
            ),
            model=types.SimpleNamespace(_sfc_diag=tuple(sfc)),
        ))

    def test_flag_on_feeds_all_five_new_fields(self, mesh):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _cloud_collector(mesh)
        fake = self._fake(mesh, dc, clear_sky_on=True, with_cs_slots=True)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_rsutcs"], 77.0, rtol=1e-9)
        np.testing.assert_allclose(out["field_2d_rlutcs"], 262.0, rtol=1e-9)
        for k in ("clt", "clwvi", "clivi"):
            assert f"field_2d_{k}" in out, k
        # Clear-sky inequalities on the uniform synthetic fluxes.
        assert np.all(out["field_2d_rsutcs"] <= out["field_2d_rsut"] + 1e-9)
        assert np.all(out["field_2d_rlutcs"] >= out["field_2d_rlut"] - 1e-9)

    def test_flag_off_feeds_none_of_the_new_fields(self, mesh):
        """Default OFF: slots 10/11 are never produced upstream AND the
        cloud tracers are not forwarded — none of the five new fields may
        appear even though q_c/q_i sit in the state."""
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _cloud_collector(mesh)
        fake = self._fake(mesh, dc, clear_sky_on=False, with_cs_slots=False)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        for k in ("rsutcs", "rlutcs", "clt", "clwvi", "clivi"):
            assert f"field_2d_{k}" not in out, k
        # ...while the pre-existing fields still flow (the feed itself ran).
        assert "field_2d_rsut" in out


class TestClearSkyPassEffective:
    """``--clear-sky-diag`` must WORK or REFUSE AUDIBLY, never silently cost
    2x radiation and publish nothing (#843 / the #1385 silent-drop class)."""

    def _f(self, **kw):
        from legoesm.driver.model_driver import clear_sky_pass_effective
        base = dict(clear_sky_diag=True, radiation="rrtmgp",
                    spatial_feed_on=True)
        return clear_sky_pass_effective(**{**base, **kw})

    def test_flag_off_is_silent_and_skips_the_pass(self):
        assert self._f(clear_sky_diag=False) == (False, None)

    def test_publishable_config_runs_the_pass_without_warning(self):
        assert self._f() == (True, None)

    def test_no_radiation_skips_with_a_reason(self):
        run, why = self._f(radiation="none")
        assert run is False
        assert why is not None and "radiation='none'" in why
        # ...and it must NOT claim the cloud trio is lost: that path needs no
        # radiation at all and is still published.
        assert "clt/clwvi/clivi is unaffected" in why

    def test_unreached_diag_boundary_skips_with_a_reason(self):
        """--days 1 --diag-days 5: the feed loop never fires, so the second
        pass would be paid on every radiation step for a file nobody writes."""
        run, why = self._f(feed_steps_reached=False)
        assert run is False
        assert why is not None and "diagnostic boundary" in why

    def test_spatial_feed_off_skips_with_a_reason_naming_the_missing_flag(self):
        """monthly_means alone feeds only the ZONAL accumulator, which holds
        none of the five new fields — so the pass must be skipped there too,
        not merely when all CMOR output is off."""
        run, why = self._f(spatial_feed_on=False)
        assert run is False
        assert why is not None and "--cmip-output" in why
        assert "zonal" in why

    def test_run_mpas_uses_the_helper_for_the_radiation_config(self):
        """The gate must reach the RadiationConfig the MPAS lane BUILDS —
        passing the raw flag there is the defect this helper exists to stop.
        Asserted on the AST of the symbol that runs (_run_column)."""
        import ast
        import inspect
        import textwrap

        from legoesm.driver.model_driver import ModelDriver

        tree = ast.parse(textwrap.dedent(
            inspect.getsource(ModelDriver._run_column)))
        kw = [k for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Name)
              and n.func.id == "RadiationConfig"
              for k in (n.keywords or []) if k.arg == "clear_sky_diag"]
        assert len(kw) == 1, (
            "expected exactly one RadiationConfig(clear_sky_diag=...) in "
            "_run_column")
        names = {n.attr for n in ast.walk(kw[0].value)
                 if isinstance(n, ast.Attribute)}
        assert "_mpas_clear_sky_effective" in names, (
            "_run_column passes the RAW flag into RadiationConfig; it must pass "
            "the publishability-checked value from clear_sky_pass_effective.")
        assert "clear_sky_diag" not in names


class TestClearSkyRadiationFactory:
    """RadiationConfig.clear_sky_diag on the lean hydrostatic/MPAS factory:
    the clouds-off second pass attaches sw_up_toa_clr/lw_up_toa_clr; off
    (default) leaves them None; unsupported model types refuse loudly."""

    @pytest.fixture(scope="class")
    def mpas_setup(self):
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_init_mpas,
        )
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.grids.voronoi import create_voronoi_mesh

        mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
        sig = create_sigma_coordinate(NLEV, sigma_top=0.05)
        state = held_suarez_init_mpas(mesh, sig, T_init=285.0,
                                      perturbation_amplitude=0.0)
        return mesh, sig, state

    def _fn(self, clear_sky_diag):
        from legoesm.atmosphere.physics.radiation.config import (
            RadiationConfig,
        )
        from legoesm.atmosphere.physics.radiation.integration import (
            make_radiation_physics,
        )
        cfg = RadiationConfig(scheme="gray", clear_sky_diag=clear_sky_diag)
        return make_radiation_physics(cfg, model_type="mpas")

    def test_flag_off_leaves_clear_sky_fields_none(self, mpas_setup):
        mesh, sig, state = mpas_setup
        t = self._fn(False)(state, mesh, sig)
        assert t.sw_up_toa_clr is None
        assert t.lw_up_toa_clr is None
        assert t.sw_up_toa is not None    # all-sky diagnostics unaffected

    def test_flag_on_attaches_clear_sky_toa(self, mpas_setup):
        """Gray radiation has no cloud interaction, so the clouds-off second
        pass must reproduce the all-sky TOA fluxes exactly — a plumbing
        check that is also the correct clear-sky value for gray."""
        mesh, sig, state = mpas_setup
        t = self._fn(True)(state, mesh, sig)
        assert t.sw_up_toa_clr is not None
        assert t.lw_up_toa_clr is not None
        sw = np.asarray(t.sw_up_toa.data)
        sw_clr = np.asarray(t.sw_up_toa_clr.data)
        lw = np.asarray(t.lw_up_toa.data)
        lw_clr = np.asarray(t.lw_up_toa_clr.data)
        assert np.all(np.isfinite(sw_clr)) and np.all(np.isfinite(lw_clr))
        np.testing.assert_allclose(sw_clr, sw, rtol=1e-12)
        np.testing.assert_allclose(lw_clr, lw, rtol=1e-12)
        # The heating that drives the model comes from the ALL-SKY pass
        # only: with the flag toggled the tendency must be identical.
        t_off = self._fn(False)(state, mesh, sig)
        np.testing.assert_allclose(np.asarray(t.dT_dt.data),
                                   np.asarray(t_off.dT_dt.data), rtol=0,
                                   atol=0)

    def test_unwired_model_type_refuses_loudly(self):
        from legoesm.atmosphere.physics.radiation.config import (
            RadiationConfig,
        )
        from legoesm.atmosphere.physics.radiation.integration import (
            make_radiation_physics,
        )
        cfg = RadiationConfig(scheme="gray", clear_sky_diag=True)
        with pytest.raises(NotImplementedError, match="clear_sky_diag"):
            make_radiation_physics(cfg, model_type="spectral_pe")

    def test_rrtmgp_clear_sky_inequalities(self, mpas_setup):
        """The PHYSICS of rsutcs/rlutcs, on the real RRTMGP cloud optics
        (the gray test above can only check plumbing — gray radiation has no
        cloud interaction, so its clear sky is trivially the all-sky value).
        Removing the clouds must reflect LESS shortwave (rsutcs <= rsut) and
        emit MORE longwave (rlutcs >= rlut), STRICTLY and pointwise, in the
        same +up CMOR sign convention as rsut/rlut.  The all-sky heating —
        the only thing that reaches the state — must be bit-identical with
        the diagnostic on or off.

        NOTE on the state: the shared ``mpas_setup`` fixture is ISOTHERMAL,
        and a positive LW cloud radiative effect needs cloud tops COLDER
        than the surface.  On the isothermal column the two passes differ by
        only ~0.2 W/m2 of spectral/surface-emissivity residual and the sign
        of ``rlutcs - rlut`` is meaningless (measured: -0.23 W/m2).  So this
        test imposes a standard-troposphere lapse rate first — the LW
        inequality is a property of a stratified atmosphere, not an
        identity."""
        from legoesm.atmosphere.physics.clouds.config import build_cloud_config
        from legoesm.atmosphere.physics.radiation.config import (
            RRTMGPConfig,
            RadiationConfig,
        )
        from legoesm.atmosphere.physics.radiation.integration import (
            make_radiation_physics,
        )
        from legoesm.thermo import saturation_mixing_ratio

        mesh, sig, state = mpas_setup
        p_full = sig.pressure_at_full(state.p_s.data)
        # T = T_s (p/p_s)^(R_d*Gamma/g), Gamma = 6.5 K/km (ICAO troposphere),
        # floored at a 200 K stratosphere -> cold cloud tops over a warm
        # surface (T_sfc = T[..., -1] in the radiation physics_fn).
        _expo = constants.R_d * 6.5e-3 / constants.g
        t_lapse_k = np.maximum(
            np.asarray(state.T.data)
            * np.asarray(p_full / state.p_s.data[..., None]) ** _expo,
            200.0)
        state = state._replace(T=state.T.replace(data=t_lapse_k))
        # Near-saturated column so the sundqvist fraction + its in-cloud
        # condensate floor give radiatively ACTIVE cloud (a dry column would
        # make both passes identical and the test vacuous).
        q_sat = saturation_mixing_ratio(t_lapse_k, p_full)
        _z = q_sat * 0.0

        def _f(name, d):
            return Field(data=d, name=name, dims=("nCells", "nlev"),
                         units="kg/kg")

        moist = state._replace(tracers={
            "q_v": _f("q_v", 0.95 * q_sat),
            "q_c": _f("q_c", _z), "q_i": _f("q_i", _z)})

        def _run(clear_sky):
            cfg = RadiationConfig(
                scheme="rrtmgp", cloud_scheme="sundqvist",
                rrtmgp=RRTMGPConfig(include_clouds=True),
                cloud_config=build_cloud_config("sundqvist",
                                                convective_cloud=False),
                clear_sky_diag=clear_sky)
            return make_radiation_physics(cfg, model_type="mpas")(
                moist, mesh, sig)

        t = _run(True)
        sw, sw_c = (np.asarray(t.sw_up_toa.data),
                    np.asarray(t.sw_up_toa_clr.data))
        lw, lw_c = (np.asarray(t.lw_up_toa.data),
                    np.asarray(t.lw_up_toa_clr.data))
        assert np.all(np.isfinite(sw_c)) and np.all(np.isfinite(lw_c))
        # STRICT: a >= that also passes when the second pass silently
        # returned the all-sky fluxes would prove nothing.
        assert np.all(sw_c < sw), f"min SW CRE {np.min(sw - sw_c)}"
        assert np.all(lw_c > lw), f"min LW CRE {np.min(lw_c - lw)}"
        # ...and on the AREA mean (the form the CMOR budget is judged on).
        w = np.asarray(mesh.areaCell)
        w = w / w.sum()
        assert float(sw_c @ w) < float(sw @ w)
        assert float(lw_c @ w) > float(lw @ w)
        # Trajectory neutrality under the real optics.
        np.testing.assert_array_equal(np.asarray(t.dT_dt.data),
                                      np.asarray(_run(False).dT_dt.data))


class TestSurfaceRadiationFeed:
    """Surface radiation (rsds/rsus/rlds/rlus) from the ``_sfc_diag`` slots:
    the downwelling pair is slots 8/9 (the fluxes the interactive land reads),
    the upwelling pair is down minus the net slots 0/1 (``+into surface``, so
    ``net = down - up``) — all from the SAME radiation call."""

    SW_NET, LW_NET, SW_DN, LW_DN = 150.0, -60.0, 200.0, 300.0

    def _fake(self, mesh, dc, *, with_down, via_accum):
        import types

        from legoesm.driver.model_driver import _MPASSfcFluxAccum

        sigma_full = np.linspace(0.05, 0.98, NLEV)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        def _slots(sw_net, lw_net, sw_dn, lw_dn):
            sfc = [None] * 14
            sfc[0] = _field(np.full(n, sw_net))
            sfc[1] = _field(np.full(n, lw_net))
            sfc[2] = _field(np.full(n, 2.0e-5))
            if with_down:
                sfc[8] = _field(np.full(n, sw_dn))
                sfc[9] = _field(np.full(n, lw_dn))
            return tuple(sfc)

        acc = None
        if via_accum:
            # Two per-step samples whose MEAN is the class constant; the
            # end-of-interval snapshot (below) is deliberately different.
            acc = _MPASSfcFluxAccum()
            acc.add(_slots(self.SW_NET - 10, self.LW_NET - 10,
                           self.SW_DN - 10, self.LW_DN - 10))
            acc.add(_slots(self.SW_NET + 10, self.LW_NET + 10,
                           self.SW_DN + 10, self.LW_DN + 10))
        snap = _slots(self.SW_NET + 99, self.LW_NET + 99,
                      self.SW_DN + 99, self.LW_DN + 99) if via_accum else \
            _slots(self.SW_NET, self.LW_NET, self.SW_DN, self.LW_DN)
        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        ns = types.SimpleNamespace(
            diagnostics=dc,
            grid=mesh,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0)),
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None,
            ),
            model=types.SimpleNamespace(_sfc_diag=snap),
        )
        if acc is not None:
            ns._mpas_sfc_accum = acc
        return _as_driver(ns)

    @pytest.mark.parametrize("via_accum", [False, True])
    def test_four_surface_fluxes_published(self, mesh, via_accum):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        fake = self._fake(mesh, dc, with_down=True, via_accum=via_accum)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        # Interval MEAN when the accumulator runs (the +/-10 samples average
        # to the constant, the +99 snapshot must not leak through).
        np.testing.assert_allclose(out["field_2d_rsds"], self.SW_DN, rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_rlds"], self.LW_DN, rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_rsus"],
                                   self.SW_DN - self.SW_NET, rtol=1e-6)
        np.testing.assert_allclose(out["field_2d_rlus"],
                                   self.LW_DN - self.LW_NET, rtol=1e-6)
        # CMOR signs: every surface flux non-negative; rlus = sigma T^4-like.
        for k in ("rsds", "rsus", "rlds", "rlus"):
            assert np.all(out[f"field_2d_{k}"] >= 0.0), k

    def test_without_downwelling_slots_publishes_none(self, mesh):
        """A physics path that exports only the NET pair (no slots 8/9)
        must not publish a surface-radiation field — never a net flux under
        a downwelling/upwelling CMOR name."""
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        fake = self._fake(mesh, dc, with_down=False, via_accum=False)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        for k in ("rsds", "rsus", "rlds", "rlus"):
            assert f"field_2d_{k}" not in out, k
        assert "field_2d_pr" in out

    def test_downwelling_slots_are_accumulated(self):
        """The per-step accumulator must average slots 8/9 like every other
        flux slot — a snapshot at a fixed clock time keeps the full diurnal
        pattern under a ``time: mean`` label (#1353)."""
        from legoesm.driver.model_driver import _MPASSfcFluxAccum

        assert 8 in _MPASSfcFluxAccum.SLOTS
        assert 9 in _MPASSfcFluxAccum.SLOTS



class TestSnowfallFeed:
    """CMOR prsn = the physics' own frozen surface flux (``_sfc_diag``
    ``precip_frozen`` slot, the one the land's snowfall reads), an interval
    mean like pr; absent when the physics does not export it."""

    PR, PRSN = 3.0e-5, 1.2e-5

    def _fake(self, mesh, dc, *, with_frozen, via_accum):
        import types

        from legoesm.core.state import (
            MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS)
        from legoesm.driver.model_driver import (
            _MPASSfcFluxAccum, _sfc_diag_slot)

        f = _base_fields(mesh, np.linspace(0.05, 0.98, NLEV))
        n = f["p_s"].shape[0]
        n_slots = len(MPAS_SFC_DIAG_BASE_KEYS) + len(MPAS_SFC_DIAG_EXTRA_KEYS)
        k = _sfc_diag_slot("precip_frozen")

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        def _slots(pr, prsn):
            sfc = [None] * n_slots
            sfc[2] = _field(np.full(n, pr))
            if with_frozen:
                sfc[k] = _field(np.full(n, prsn))
            return tuple(sfc)

        acc = None
        if via_accum:
            acc = _MPASSfcFluxAccum()
            acc.add(_slots(self.PR - 1e-5, self.PRSN - 1e-5))
            acc.add(_slots(self.PR + 1e-5, self.PRSN + 1e-5))
            snap = _slots(self.PR * 9, self.PRSN * 9)   # must not leak
        else:
            snap = _slots(self.PR, self.PRSN)
        ns = types.SimpleNamespace(
            diagnostics=dc, grid=mesh,
            config=types.SimpleNamespace(
                output=types.SimpleNamespace(diag_days=1.0)),
            state=types.SimpleNamespace(
                u=_field(np.zeros((int(mesh.nEdges), NLEV))),
                T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None),
            model=types.SimpleNamespace(_sfc_diag=snap),
        )
        if acc is not None:
            ns._mpas_sfc_accum = acc
        return _as_driver(ns)

    @pytest.mark.parametrize("via_accum", [False, True])
    def test_prsn_published_from_frozen_slot(self, mesh, via_accum):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        ModelDriver._feed_mpas_cmip_accumulators(
            self._fake(mesh, dc, with_frozen=True, via_accum=via_accum),
            day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_prsn"], self.PRSN, rtol=1e-9)
        np.testing.assert_allclose(out["field_2d_pr"], self.PR, rtol=1e-9)

    def test_without_frozen_slot_publishes_no_prsn(self, mesh):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        ModelDriver._feed_mpas_cmip_accumulators(
            self._fake(mesh, dc, with_frozen=False, via_accum=False),
            day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert "field_2d_prsn" not in out
        assert "field_2d_pr" in out

    def test_frozen_slot_is_accumulated(self):
        from legoesm.driver.model_driver import (
            _MPASSfcFluxAccum, _sfc_diag_slot)

        assert _sfc_diag_slot("precip_frozen") in _MPASSfcFluxAccum.SLOTS

    def test_prsn_written_to_amon(self, mesh, tmp_path):
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter

        dc, _ = _make_collector(mesh)
        dc.cf_writer = CFWriter(
            output_dir=tmp_path, experiment_id="amip",
            model_id="legoESM", ref_date="1979-01-01")
        nlat, nlon = dc._cmip_nlat, dc._cmip_nlon
        dc._write_cmip_data({
            "months": [(0, 1)],
            "field_2d_prsn": np.full((1, nlat, nlon), self.PRSN)})
        files = sorted(tmp_path.rglob("prsn_Amon_*.nc"))
        assert files
        with xr.open_dataset(files[0]) as ds:
            assert ds["prsn"].attrs["units"] == "kg m-2 s-1"
            np.testing.assert_allclose(ds["prsn"].values, self.PRSN)


class TestSeaIceSnowFeed:
    """Prescribed sea-ice concentration (SImon siconc) and the land's snow
    water equivalent (LImon snw, a mean WHERE LAND) reach the CMOR feed as
    state samples, and land-ice is a registered output table."""

    SIC, SNW = 0.4, 50.0

    def _fake(self, mesh, dc, *, with_land):
        import types

        sigma_full = np.linspace(0.05, 0.98, NLEV)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        latc = np.asarray(mesh.latCell)

        def _field(a):
            return types.SimpleNamespace(data=np.asarray(a))

        u_edge = np.zeros((int(mesh.nEdges), NLEV))
        f_land = (latc > 0.0).astype(float)           # land = NH, sea = SH
        ns = types.SimpleNamespace(
            diagnostics=dc,
            grid=mesh,
            config=types.SimpleNamespace(T_ice=271.35),
            get_sst_sic=lambda day: (np.full(n, 280.0), np.full(n, self.SIC)),
            state=types.SimpleNamespace(
                u=_field(u_edge), T=_field(f["T"]), p_s=_field(f["p_s"]),
                phis=_field(f["phis"]), tracers=None, v=None,
            ),
            model=types.SimpleNamespace(_sfc_diag=None),
        )
        if with_land:
            ns._land_ml_state = types.SimpleNamespace(
                snow_depth=np.where(f_land > 0, self.SNW, 0.0))
            ns._f_land = f_land
        return _as_driver(ns), f_land

    def test_siconc_and_snw_published(self, mesh):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        fake, f_land = self._fake(mesh, dc, with_land=True)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_siconc"], 100.0 * self.SIC,
                                   rtol=1e-9)
        snw = out["field_2d_snw"][0]
        f_t = dc._regrid_to_latlon_2d(f_land)
        # Mean WHERE LAND: exactly the land value wherever the target cell
        # has any land, missing (NaN -> 1e20 in the file) where it has none.
        land_t = f_t > 0.0
        assert land_t.any() and (~land_t).any()
        np.testing.assert_allclose(snw[land_t], self.SNW, rtol=1e-9)
        assert np.all(np.isnan(snw[~land_t]))

    def test_no_land_model_publishes_no_snw(self, mesh):
        from legoesm.driver.model_driver import ModelDriver

        dc, _ = _make_collector(mesh)
        fake, _ = self._fake(mesh, dc, with_land=False)
        ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert "field_2d_snw" not in out
        assert "field_2d_siconc" in out

    def test_snw_without_land_fraction_is_refused(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        with pytest.raises(ValueError, match="land_fraction"):
            dc.feed_cmip_accumulators_native(day=15.0, **f,
                                             snw=np.full(n, 1.0))
        assert dc._spatial_monthly._max_count_ever == 0

    def test_land_ice_table_registered_and_written(self, mesh, tmp_path):
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import (
            CFWriter, CMOR_TABLES, lookup_cmor_entry, table_realm)

        assert "LImon" in CMOR_TABLES
        assert table_realm("LImon") == "landIce"
        tbl, entry = lookup_cmor_entry("snw")
        assert tbl == "LImon"
        assert entry["cell_methods"] == "area: mean where land time: mean"

        dc, _ = _make_collector(mesh)
        dc.cf_writer = CFWriter(
            output_dir=tmp_path, experiment_id="amip",
            model_id="legoESM", ref_date="1979-01-01")
        nlat, nlon = dc._cmip_nlat, dc._cmip_nlon
        snw = np.full((1, nlat, nlon), 50.0)
        snw[0, 0, :] = np.nan                      # a no-land row
        dc._write_cmip_data({
            "months": [(0, 1)],
            "field_2d_snw": snw,
            "field_2d_siconc": np.full((1, nlat, nlon), 40.0),
        })
        snw_files = sorted(tmp_path.rglob("snw_LImon_*.nc"))
        sic_files = sorted(tmp_path.rglob("siconc_SImon_*.nc"))
        assert snw_files and sic_files
        with xr.open_dataset(snw_files[0], mask_and_scale=False) as ds:
            assert ds["snw"].attrs["units"] == "kg m-2"
            fill = np.float32(1.0e20)          # CMIP6 sentinel in the var dtype
            assert ds["snw"].attrs["_FillValue"] == fill
            assert np.all(ds["snw"].values[0, 0, :] == fill)
            assert np.allclose(ds["snw"].values[0, 1:, :], 50.0)


class TestGeopotentialSstDailyFeed:
    """zg (plev19 monthly, 850 hPa daily), tos (Omon monthly, Oday daily) and
    daily rlut reach the accumulators and the CMIP6 files."""

    def _feed(self, dc, mesh, sigma_full, day=15.0):
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        # Height falls with sigma: ~ -8 km * ln(sigma), surface at phis/g = 0.
        zg = -8000.0 * np.log(sigma_full)[None, :] * np.ones((n, 1))
        return dc.feed_cmip_accumulators_native(
            day=day, **f, zg=zg, tos=np.full(n, 290.0), rlut=np.full(n, 238.0),
            u_east=np.zeros((n, NLEV)), v_north=np.zeros((n, NLEV)),
            flux_interval_days=1.0)

    def test_monthly_zg_and_tos(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        assert self._feed(dc, mesh, sigma_full) is True
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_2d_tos"], 290.0, rtol=1e-9)
        zg = out["field_3d_zg"][0]                       # (lat, lon, plev)
        assert zg.shape[-1] == len(CMIP6_PLEV19)
        col = zg[zg.shape[0] // 2, 0, :]
        finite = np.isfinite(col)
        assert finite.sum() >= 3
        # plev19 is sorted ascending in pressure in the file axis: height
        # must not increase with pressure (equal only where the bounded
        # interpolation clamps above the model top / below the ground).
        p = np.sort(CMIP6_PLEV19)[finite]
        d = np.diff(col[finite]) * np.diff(p)
        assert np.all(d <= 0.0) and np.sum(d < 0.0) >= 3

    def test_daily_rlut_tos_zg850_bins(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        self._feed(dc, mesh, sigma_full)
        daily = dc._spatial_daily._data
        # Interval-mean flux rlut bins to the covered day (15), like pr;
        # the state samples tos / zg850 to the endpoint day (16).
        assert "rlut" in daily.get((0, 15), {})
        assert "tos" in daily.get((0, 16), {}) and "zg850" in daily.get((0, 16), {})
        _sum, _n = daily[(0, 16)]["zg850"][:2]       # bucket = [sum, count, ...]
        zg850 = np.asarray(_sum) / _n
        assert np.nanmax(np.abs(zg850 - (-8000.0 * np.log(0.85)))) < 300.0

    def test_daily_files_use_oday_and_day_tables(self, mesh, tmp_path):
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter
        dc, sigma_full = _make_collector(mesh)
        dc.cf_writer = CFWriter(output_dir=tmp_path, experiment_id="amip",
                                model_id="legoESM", ref_date="1979-01-01")
        for d in (15.0, 16.0):
            self._feed(dc, mesh, sigma_full, day=d)
        dc.finalize_cmip_daily(current_day=17.0)
        tos_files = sorted(tmp_path.rglob("tos_Oday_*.nc"))
        zg_files = sorted(tmp_path.rglob("zg_day_*.nc"))
        rlut_files = sorted(tmp_path.rglob("rlut_day_*.nc"))
        assert tos_files and zg_files and rlut_files
        with xr.open_dataset(zg_files[0]) as ds:
            assert float(ds["plev"].values.ravel()[0]) == 85000.0
        with xr.open_dataset(tos_files[0]) as ds:
            assert ds["tos"].attrs["units"] == "K"


class TestDailySurfacePressure:
    def test_daily_ps_is_written_to_cfday(self, mesh, tmp_path):
        """CMIP6 has no daily ps in the day table; it goes to CFday."""
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter
        dc, sigma_full = _make_collector(mesh)
        dc.cf_writer = CFWriter(output_dir=tmp_path, experiment_id="amip",
                                model_id="legoESM", ref_date="1979-01-01")
        f = _base_fields(mesh, sigma_full)
        for d in (15.0, 16.0):
            dc.feed_cmip_accumulators_native(day=d, **f)
        assert "ps" in dc._spatial_daily._data[(0, 16)]
        dc.finalize_cmip_daily(current_day=17.0)
        files = sorted(tmp_path.rglob("ps_CFday_*.nc"))
        assert files and not list(tmp_path.rglob("ps_day_*.nc"))
        with xr.open_dataset(files[0]) as ds:
            np.testing.assert_allclose(ds["ps"].values, 1.0e5, rtol=1e-6)


class TestRtmtAndDailyExports:
    """rtmt (Amon) from the fed TOA trio, and daily copies of the fed 2-D
    fields: rsut/rsdt (CFday), hfls hfss rlds rlus rsds rsus prsn clt snw
    (day)."""

    SFC = dict(rsds=180.0, rsus=25.0, rlds=330.0, rlus=390.0, prsn=4.0e-6)
    DAILY_FLUX = ("rsut", "rsdt", "hfls", "hfss", "rlds", "rlus", "rsds",
                  "rsus", "prsn")

    def _feed(self, dc, mesh, sigma_full, day, **extra):
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        vals = {**FLUXES, **self.SFC}
        dc.feed_cmip_accumulators_native(
            day, **f, flux_interval_days=1.0,
            snw=np.full(n, 50.0), land_fraction=np.full(n, 0.5),
            **{k: np.full(n, v) for k, v in vals.items()}, **extra)

    def test_rtmt_is_rsdt_minus_rsut_minus_rlut(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        self._feed(dc, mesh, sigma_full, 15.0)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        want = FLUXES["rsdt"] - FLUXES["rsut"] - FLUXES["rlut"]
        np.testing.assert_allclose(out["field_2d_rtmt"], want, rtol=1e-12)

    def test_rtmt_absent_without_the_full_trio(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        dc.feed_cmip_accumulators_native(
            15.0, **f, rsdt=np.full(n, 340.0), rsut=np.full(n, 99.0))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert "field_2d_rtmt" not in out

    def test_daily_fluxes_bin_to_covered_day_state_to_endpoint(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        self._feed(dc, mesh, sigma_full, 15.0)
        daily = dc._spatial_daily._data
        for name in self.DAILY_FLUX:
            assert name in daily.get((0, 15), {}), name
            assert name not in daily.get((0, 16), {}), name
        assert "snw" in daily.get((0, 16), {})
        assert "rtmt" not in daily.get((0, 15), {})   # no daily CMIP6 rtmt

    def test_daily_clt_is_fed_and_carries_the_cloud_note(self, mesh):
        from legoesm.atmosphere.physics.clouds.config import build_cloud_config
        dc, sigma_full = _make_collector(
            mesh, cloud_config=build_cloud_config("xu_randall"))
        f = _base_fields(mesh, sigma_full)
        n = f["p_s"].shape[0]
        q_v = 1.0e-3 * (1.0 - sigma_full)[None, :] * np.ones((n, 1))
        vert = np.exp(-((sigma_full - 0.55) ** 2) / 0.02)
        q_c = 3.0e-4 * vert[None, :] * np.ones((n, 1))
        dc.feed_cmip_accumulators_native(15.0, **f, q_v=q_v, q_c=q_c)
        assert "clt" in dc._spatial_daily._data[(0, 16)]   # state: endpoint day
        attrs = dc._daily_extreme_attrs()
        assert attrs["clt"]["comment"].startswith("Stratiform layer cloud")

    def test_files_land_in_the_cmip6_tables(self, mesh, tmp_path):
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter
        dc, sigma_full = _make_collector(mesh)
        dc.cf_writer = CFWriter(output_dir=tmp_path, experiment_id="amip",
                                model_id="legoESM", ref_date="1979-01-01")
        for d in (15.0, 16.0):
            self._feed(dc, mesh, sigma_full, d)
        dc.finalize_cmip_daily(current_day=17.0)
        for name in ("rsut", "rsdt"):
            assert sorted(tmp_path.rglob(f"{name}_CFday_*.nc")), name
            assert not list(tmp_path.rglob(f"{name}_day_*.nc")), name
        for name in ("hfls", "hfss", "rlds", "rlus", "rsds", "rsus", "prsn",
                     "snw"):
            assert sorted(tmp_path.rglob(f"{name}_day_*.nc")), name
        with xr.open_dataset(sorted(tmp_path.rglob("snw_day_*.nc"))[0]) as ds:
            assert ds["snw"].attrs["cell_methods"] == (
                "area: mean where land time: mean")
        dc._write_cmip_data(dc._spatial_monthly.finalize(min_sample_fraction=0))
        files = sorted(tmp_path.rglob("rtmt_Amon_*.nc"))
        assert files
        with xr.open_dataset(files[0]) as ds:
            assert ds["rtmt"].attrs["positive"] == "down"
            np.testing.assert_allclose(ds["rtmt"].values, 3.0, rtol=1e-5)


class TestCmipWriterIdentity:
    def test_collector_passes_identity_and_drs_tree_to_writer(self, tmp_path):
        sigma_full = np.linspace(0.05, 0.98, NLEV)
        dc = DiagnosticCollector(
            nlev=NLEV, sigma_full=sigma_full, dsigma=np.full(NLEV, 1.0 / NLEV),
            experiment_id="amip", cmip_output=True, n_days=30,
            output_dir=str(tmp_path), cmip_resolution_deg=10.0,
            cmip_drs_tree=True, cmip_institution_id="INST-X",
            cmip_source_id="SRC-1-0", cmip_variant_label="r2i1p1f1")
        w = dc.cf_writer
        assert (w.drs_tree, w.institution_id, w.model_id, w.variant_label) == (
            True, "INST-X", "SRC-1-0", "r2i1p1f1")
        rel = w._output_path("tas", "Amon").relative_to(tmp_path / "cmor")
        assert rel.parts[:7] == ("CMIP6", "CMIP", "INST-X", "SRC-1-0", "amip",
                                 "r2i1p1f1", "Amon")
        assert rel.name == "tas_Amon_SRC-1-0_amip_r2i1p1f1_gn.nc"

    def test_defaults_keep_the_flat_layout(self, tmp_path):
        sigma_full = np.linspace(0.05, 0.98, NLEV)
        dc = DiagnosticCollector(
            nlev=NLEV, sigma_full=sigma_full, dsigma=np.full(NLEV, 1.0 / NLEV),
            experiment_id="amip", cmip_output=True, n_days=30,
            output_dir=str(tmp_path), cmip_resolution_deg=10.0)
        w = dc.cf_writer
        assert (w.drs_tree, w.institution_id, w.model_id, w.variant_label) == (
            False, "CU", "legoESM-1-0", "r1i1p1f1")
        assert w._output_path("tas", "Amon").parent == tmp_path / "cmor" / "Amon"


class TestHur:
    """hur (Amon plev19): q_v / q_sat on model levels, water above 0 C and
    ice below (the CMIP6 table comment), then plev19 + regrid like ta."""

    def _qsat_switch(self, dc, T, p_s):
        from legoesm.thermo import (
            saturation_specific_humidity, saturation_specific_humidity_ice)
        p = np.asarray(dc._p_full(p_s))
        liq = np.asarray(saturation_specific_humidity(T, p))
        ice = np.asarray(saturation_specific_humidity_ice(T, p))
        return np.where(T >= constants.T_freeze, liq, ice), liq

    def test_half_saturated_column_reads_50_percent_across_freezing(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        f = _base_fields(mesh, sigma_full)
        # Column spanning the freezing level: 240 K aloft to 290 K below.
        T = np.broadcast_to(240.0 + 50.0 * sigma_full, f["T"].shape).copy()
        assert T.min() < constants.T_freeze < T.max()
        f["T"] = T
        qs, liq = self._qsat_switch(dc, T, f["p_s"])
        assert np.max(np.abs(qs / liq - 1.0)) > 0.05   # ice branch matters
        dc.feed_cmip_accumulators_native(15.0, **f, q_v=0.5 * qs)
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        np.testing.assert_allclose(out["field_3d_hur"], 50.0, rtol=1e-9)

    def test_hur_absent_without_q_v(self, mesh):
        dc, sigma_full = _make_collector(mesh)
        dc.feed_cmip_accumulators_native(15.0, **_base_fields(mesh, sigma_full))
        out = dc._spatial_monthly.finalize(min_sample_fraction=0)
        assert "field_3d_hur" not in out

    def test_hur_file_is_amon_plev19_percent(self, mesh, tmp_path):
        xr = pytest.importorskip("xarray")
        from legoesm.io.cmor_output import CFWriter
        dc, sigma_full = _make_collector(mesh)
        dc.cf_writer = CFWriter(output_dir=tmp_path, experiment_id="amip",
                                model_id="legoESM", ref_date="1979-01-01")
        f = _base_fields(mesh, sigma_full)
        qs, _ = self._qsat_switch(dc, f["T"], f["p_s"])
        dc.feed_cmip_accumulators_native(15.0, **f, q_v=0.5 * qs)
        dc._write_cmip_data(dc._spatial_monthly.finalize(min_sample_fraction=0))
        [path] = sorted(tmp_path.rglob("hur_Amon_*.nc"))
        with xr.open_dataset(path) as ds:
            assert ds["hur"].attrs["units"] == "%"
            assert ds["hur"].sizes["plev"] == 19
