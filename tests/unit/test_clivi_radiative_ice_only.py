"""CMOR ``clivi`` reports the cloud-ice tracer only, never snow or graupel.

User decision 2026-12-23: ice only in every configuration.  CMIP6 asks for
precipitating ice "ONLY IF the precipitating hydrometeor affects the
calculation of radiative transfer in model"; runs whose radiation reads snow
(``CloudConfig.cam6_snow_in_rad``, ``radiation='ecrad_ifs'``) differ from that
definition, and the NetCDF comment says so.
"""
from __future__ import annotations



def test_snow_and_graupel_are_not_summed_into_the_ice_path():
    """The defect: q_frozen must not accumulate q_s/q_g.

    Asserted against ``DiagnosticCollector.collect``, the method that actually
    computes clivi -- not a wrapper.
    """
    import inspect

    from legoesm.driver.diagnostics import DiagnosticCollector

    src = inspect.getsource(DiagnosticCollector.collect)
    # The old code looped over (q_i, q_s, q_g) accumulating into q_frozen.
    assert "for q_frz in (q_i, q_s, q_g)" not in src, (
        "snow and graupel are being summed into clivi again")
    assert "q_frozen = q_i\n" in src, (
        "clivi's frozen path is no longer plain cloud ice")


def test_mpas_driver_feed_ignores_snow_and_graupel():
    """MPAS lane, driver state to published plane: snow and graupel tracers
    leave clivi/clwvi unchanged, cloud ice does not."""
    from types import SimpleNamespace as NS

    import jax.numpy as jnp
    import numpy as np

    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.grids.factory import create_grid
    from tests.unit.test_mpas_cmip_accumulator_feed import (
        _as_driver,
        _make_collector,
        _synthetic_cell_fields,
    )

    mesh = create_grid("mpas", 1, lloyd_iterations=1)
    n = int(mesh.nCells)

    def _run(q_i, q_s, q_g):
        dc, sigma_full, _ = _make_collector(mesh)
        dc._cloud_config = build_cloud_config("sundqvist", convective_cloud=False)
        f = _synthetic_cell_fields(mesh, sigma_full)
        shape = np.shape(f["T"])
        tracers = {k: NS(data=jnp.full(shape, v)) for k, v in dict(
            q_v=1.0e-10, q_c=2.0e-4, q_i=q_i, q_s=q_s, q_g=q_g).items()}
        driver = _as_driver(NS(
            state=NS(T=NS(data=f["T"]), p_s=NS(data=f["p_s"]),
                     u=NS(data=f["u_edge"]), phis=NS(data=f["phis"]),
                     tracers=tracers),
            grid=mesh, model=NS(_sfc_diag=None),
            config=NS(T_ice=260.0, output=NS(clear_sky_diag=True)),
            get_sst_sic=lambda day: (jnp.full(n, 280.0), jnp.zeros(n))))
        kw = ModelDriver._mpas_cmip_native_kwargs(driver, 0.5, dc)
        dc.feed_cmip_accumulators_native(0.5, **kw)
        return dc._spatial_monthly.finalize(min_sample_fraction=0)

    dry, wet = _run(1.0e-4, 0.0, 0.0), _run(1.0e-4, 5.0e-4, 2.0e-4)
    icy = _run(3.0e-4, 0.0, 0.0)
    for k in ("field_2d_clivi", "field_2d_clwvi"):
        np.testing.assert_array_equal(dry[k], wet[k])
        assert np.nanmin(icy[k] - dry[k]) > 0.0


def test_snow_and_graupel_do_not_change_the_EMITTED_clivi():
    """Numerical end-to-end: run ``collect`` twice and compare emitted planes.

    The source assertions above are SYNTACTIC -- `q_frozen = q_i` followed by
    `q_frozen += q_s` would satisfy them (codex review). This runs the real
    collector with zero vs large snow/graupel and requires the published
    ``clivi``/``clwvi`` to be byte-identical, which no syntactic dodge passes.
    """
    import jax.numpy as jnp
    import numpy as np

    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.driver.diagnostics import DiagnosticCollector

    NLAT, NLON, NLEV = 36, 72, 8

    def _run(q_s, q_g):
        coll = DiagnosticCollector(
            nlev=NLEV, sigma_full=np.linspace(0.06, 0.97, NLEV),
            dsigma=np.full(NLEV, 1.0 / NLEV), experiment_id="amip",
            monthly_means=True, cmip_output=True, n_days=30,
            cmip_resolution_deg=5.0, start_year=1979)

        class _Grid:
            lat = np.deg2rad(np.linspace(-87.5, 87.5, NLAT))
            lon = np.deg2rad(np.linspace(2.5, 357.5, NLON))

        coll.set_cmip_grid_info("latlon", grid=_Grid(), start_year=1979)
        s3, s2 = (NLAT, NLON, NLEV), (NLAT, NLON)
        state = HydrostaticState(
            u=Field(jnp.zeros(s3), name="u", dims=("lat", "lon", "level"),
                    units="m/s"),
            v=Field(jnp.zeros(s3), name="v", dims=("lat", "lon", "level"),
                    units="m/s"),
            T=Field(jnp.full(s3, 265.0), name="T",
                    dims=("lat", "lon", "level"), units="K"),
            p_s=Field(jnp.full(s2, 101325.0), name="p_s", dims=("lat", "lon"),
                      units="Pa"),
            phis=Field(jnp.zeros(s2), name="phis", dims=("lat", "lon"),
                       units="m2/s2"),
        )
        coll.collect(
            elapsed_day=5.0, day=5.0, state=state,
            q_v=jnp.full(s3, 0.003), q_c=jnp.full(s3, 2.0e-4),
            q_r=jnp.zeros(s3), sst=jnp.full(s2, 290.0), sic=jnp.zeros(s2),
            precip_total=jnp.zeros(s2), sw_up_toa=jnp.full(s2, 100.0),
            lw_up_toa=jnp.full(s2, 240.0), sw_net_sfc=jnp.full(s2, 160.0),
            lw_net_sfc=jnp.full(s2, -60.0), sw_down_toa=jnp.full(s2, 340.0),
            T_ice=271.35, q_i=jnp.full(s3, 1.0e-4), q_s=q_s, q_g=q_g,
        )
        d = coll._spatial_monthly._data_2d
        out = {}
        for month in d.values():
            for k in ("clivi", "clwvi"):
                if k in month:
                    e = month[k]
                    out[k] = np.asarray(e[0] if isinstance(e, tuple) else e,
                                        dtype=float)
        return out

    z3 = jnp.zeros((NLAT, NLON, NLEV))
    dry = _run(z3, z3)
    # snow 5x the cloud ice, graupel 2x -- if summed, clivi would jump ~8x
    wet = _run(jnp.full((NLAT, NLON, NLEV), 5.0e-4),
               jnp.full((NLAT, NLON, NLEV), 2.0e-4))

    assert "clivi" in dry and "clwvi" in dry, "clivi/clwvi were not emitted"
    assert float(np.nanmax(dry["clivi"])) > 0.0, (
        "fixture emits zero ice — the comparison would be vacuous")
    for k in ("clivi", "clwvi"):
        np.testing.assert_array_equal(
            dry[k], wet[k],
            err_msg=f"{k} changed when snow/graupel were "
                    "added; they are being summed into the ice path again")
