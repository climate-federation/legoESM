"""CMOR ``clivi``/``clwvi`` count the frozen condensate the radiation READS.

CMIP6: "Includes precipitating frozen hydrometeors ONLY if the precipitating
hydrometeor affects the calculation of radiative transfer in model."  So cloud
ice always, snow only in runs whose radiation reads the snow tracer
(``radiation='ecrad_ifs'``, ``cloud_cam6_snow_in_rad``), graupel never (user
decision 2026-12-23).
"""
from __future__ import annotations

import pytest


def _cfg(**kw):
    from legoesm.driver.config import ExperimentConfig
    return ExperimentConfig(**kw)


def _collector_kwargs(monkeypatch, cfg):
    """What ``ModelDriver._create_diagnostics`` hands to the collector."""
    import types

    import numpy as np

    from legoesm.driver import model_driver as md

    class _Stop(Exception):
        pass

    seen = {}

    def _capture(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(md, "DiagnosticCollector", _capture)
    ns = types.SimpleNamespace(
        config=cfg, _output_dir="",
        sigma=types.SimpleNamespace(sigma_full=np.ones(2), dsigma=np.ones(2)))
    with pytest.raises(_Stop):
        md.ModelDriver._create_diagnostics(ns)
    return seen


@pytest.mark.parametrize("kw, reads", [
    (dict(radiation="ecrad_ifs"), True),
    (dict(radiation="rrtmgp", cloud_scheme="cam6_clubb",
          cloud_cam6_snow_in_rad=True), True),
    (dict(radiation="rrtmg", cloud_scheme="cam6_clubb",
          cloud_cam6_snow_in_rad=True), True),
    # P3's q_s is rime mass, already inside q_i
    (dict(radiation="ecrad_ifs", microphysics="p3"), False),
    (dict(radiation="rrtmgp", cloud_scheme="cam6_clubb",
          cloud_cam6_snow_in_rad=True, microphysics="p3"), False),
    (dict(radiation="ecrad_ifs", microphysics="ifs_cloudsc"), True),
    (dict(radiation="rrtmgp", cloud_scheme="cam6_clubb"), False),
    (dict(radiation="rrtmgp", cloud_scheme="sundqvist",
          cloud_cam6_snow_in_rad=True), False),
    (dict(radiation="gray", cloud_scheme="cam6_clubb",
          cloud_cam6_snow_in_rad=True), False),
    (dict(), False),
])
def test_which_runs_count_snow_and_the_collector_is_told(monkeypatch, kw, reads):
    from legoesm.driver.model_driver import snow_in_radiation

    cfg = _cfg(**kw)
    assert snow_in_radiation(cfg) is reads
    assert _collector_kwargs(monkeypatch, cfg)["snow_in_radiation"] is reads


def test_no_other_radiation_path_reads_snow_or_graupel():
    """A third snow reader (or any graupel reader) must extend
    ``snow_in_radiation`` too; this goes red until someone looks."""
    import inspect

    from legoesm.atmosphere.physics.radiation import integration

    src = inspect.getsource(integration)
    for known in (integration._extract_snow_columns,
                  integration._make_ecrad_ifs_step):
        body = inspect.getsource(known)
        assert '"q_s"' in body
        src = src.replace(body, "")
    for name in ('"q_s"', "'q_s'", '"q_g"', "'q_g'"):
        assert name not in src, f"radiation now reads {name}"


_SNOW_RUNS = (
    dict(radiation="ecrad_ifs"),
    dict(radiation="rrtmgp", cloud_scheme="cam6_clubb",
         cloud_cam6_snow_in_rad=True),
)


def _mpas_paths(cfg_kw, cloud=None, carry=None, want=("clivi", "clwvi"),
                ice_cover=None, **tracer_values):
    """Driver state to published clivi/clwvi planes on the MPAS lane.
    ``cloud`` = (cloud config, CLUBB config) of the collector, ``carry`` =
    (cloud fraction, updraft mass flux, in-cloud convective water[, plume cloud
    fraction, plume water]), ``ice_cover`` = the carried ice cover."""
    from types import SimpleNamespace as NS

    import jax.numpy as jnp
    import numpy as np

    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    from legoesm.driver.model_driver import ModelDriver, snow_in_radiation
    from legoesm.grids.factory import create_grid
    from tests.unit.test_mpas_cmip_accumulator_feed import (
        _as_driver,
        _make_collector,
        _synthetic_cell_fields,
    )

    mesh = create_grid("mpas", 1, lloyd_iterations=1)
    n = int(mesh.nCells)
    cfg = NS(T_ice=260.0, output=NS(clear_sky_diag=True), **cfg_kw)
    dc, sigma_full, _ = _make_collector(mesh)
    # Same stratiform scheme for every case: only the snow switch differs.
    dc._cloud_config = build_cloud_config("sundqvist", convective_cloud=False)
    if cloud is not None:
        from legoesm.grids.vertical import create_sigma_coordinate
        dc._cloud_config, dc._clubb_config = cloud
        dc.vcoord = create_sigma_coordinate(len(sigma_full))
    dc.snow_in_radiation = snow_in_radiation(cfg)
    f = _synthetic_cell_fields(mesh, sigma_full)
    shape = np.shape(f["T"])
    values = dict(q_v=1.0e-10, q_c=2.0e-4, q_i=1.0e-4, q_s=0.0, q_r=0.0, q_g=0.0)
    values.update(tracer_values)
    tracers = {k: NS(data=jnp.full(shape, v))
               for k, v in values.items() if v is not None}
    driver = _as_driver(NS(
        state=NS(T=NS(data=f["T"]), p_s=NS(data=f["p_s"]),
                 u=NS(data=f["u_edge"]), phis=NS(data=f["phis"]),
                 tracers=tracers),
        grid=mesh, model=NS(_sfc_diag=None), config=cfg,
        get_sst_sic=lambda day: (jnp.full(n, 280.0), jnp.zeros(n))))
    if carry is not None:
        driver._mpas_phys_state = NS(
            cloud_fraction=jnp.full(shape, carry[0]),
            conv_mass_flux_up=jnp.full((shape[0], shape[1] + 1), carry[1]),
            conv_icwmr=jnp.full(shape, carry[2]),
            mf_cloudfrac=jnp.full(shape, carry[3] if carry[3:] else 0.0),
            mf_qc=jnp.full(shape, carry[4] if carry[4:] else 0.0),
            ice_cloud_fraction=None if ice_cover is None else jnp.full(shape, ice_cover))
    kw = ModelDriver._mpas_cmip_native_kwargs(driver, 0.5, dc)
    dc.feed_cmip_accumulators_native(0.5, **kw)
    out = dc._spatial_monthly.finalize(min_sample_fraction=0)
    return tuple(out[f"field_2d_{name}"] for name in want)


@pytest.mark.parametrize("cfg_kw", _SNOW_RUNS)
def test_mpas_snow_counts_when_radiation_reads_it(cfg_kw):
    import numpy as np

    from legoesm import constants

    dry = _mpas_paths(cfg_kw)
    snowy = _mpas_paths(cfg_kw, q_s=5.0e-4, q_g=2.0e-4, q_r=3.0e-4)
    for a, b in zip(dry, snowy):
        # full snow column mass (p_s = 1e5 Pa), nothing from graupel or rain
        np.testing.assert_allclose(b - a, 5.0e-4 * 1.0e5 / constants.g, rtol=1e-5)
    for a, b in zip(dry, _mpas_paths(cfg_kw, q_s=-1.0e-6)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("cfg_kw", [
    dict(radiation="rrtmgp", cloud_scheme="cam6_clubb",
         cloud_cam6_snow_in_rad=False),
    dict(radiation="ecrad_ifs", microphysics="p3"),    # q_s = rime, inside q_i
])
def test_mpas_snow_is_left_out_when_ignored_or_already_in_q_i(cfg_kw):
    import numpy as np

    for a, b in zip(_mpas_paths(cfg_kw), _mpas_paths(cfg_kw, q_s=5.0e-4, q_g=2.0e-4)):
        np.testing.assert_array_equal(a, b)


def test_mpas_convective_water_counts_when_radiation_reads_it(monkeypatch):
    """CMIP6 clwvi covers "both large-scale and convective cloud".  The gain is
    CAM6's grid-mean convective water: deep fraction 0.1 ln(1 + 500 M), zero in
    the lowest layer, times the in-cloud water, split like the layer cloud (one
    third ice here)."""
    import numpy as np

    from legoesm import constants
    from legoesm.grids.vertical import create_sigma_coordinate
    from tests.unit.test_mpas_cmip_accumulator_feed import NLEV

    kw = dict(radiation="rrtmgp", cloud_scheme="cam6_clubb", turbulence="clubb")
    mass_flux, in_cloud = 0.01, 4.0e-4
    paths = []
    for mode in (0, 1):
        with monkeypatch.context() as patch:
            seen = _collector_kwargs(
                patch, _cfg(**kw, cloud_cam6_conv_water_in_rad=mode))
        paths.append(_mpas_paths(
            kw, cloud=(seen["cloud_config"], seen["clubb_config"]),
            carry=(0.5, mass_flux, in_cloud)))
    above_lowest = 1.0e5 * float(np.sum(create_sigma_coordinate(NLEV).dsigma[:-1]))
    gain = (0.1 * np.log(1.0 + 500.0 * mass_flux) * in_cloud
            * above_lowest / constants.g)
    (ice_off, all_off), (ice_on, all_on) = paths
    np.testing.assert_allclose(all_on - all_off, gain, rtol=1e-4)
    np.testing.assert_allclose(ice_on - ice_off, gain / 3.0, rtol=1e-4)


@pytest.mark.parametrize("factor", [None, 5.0])
def test_mpas_plume_water_counts_when_radiation_reads_it(monkeypatch, factor):
    """CLUBB-MF without deep convection: radiation counts the plume cloud, ten times
    its area (CAM7 clubb_mf_cldfrac_fac; a run can set it) with its in-cloud water,
    not in the lowest layer; the published paths and the cloud cover do too.  Without
    the switch the plume carries change nothing."""
    import numpy as np

    from legoesm import constants
    from legoesm.grids.vertical import create_sigma_coordinate
    from tests.unit.test_mpas_cmip_accumulator_feed import NLEV

    kw = dict(radiation="rrtmgp", cloud_scheme="cam6_clubb", turbulence="clubb",
              cloud_cam6_conv_water_in_rad=1)
    area, in_plume = 0.02, 4.0e-4
    paths = []
    for mf, carry in ((True, (0.5, 0.0, 0.0)), (True, (0.5, 0.0, 0.0, area, in_plume)),
                      (False, (0.5, 0.0, 0.0, area, in_plume))):
        run = dict(kw, clubb_mf=mf, clubb_prognostic=mf,
                   cloud_clubb_mf_cldfrac_fac=factor if mf else None)
        with monkeypatch.context() as patch:
            seen = _collector_kwargs(patch, _cfg(**run))
        paths.append(_mpas_paths(
            run, cloud=(seen["cloud_config"], seen["clubb_config"]), carry=carry,
            want=("clivi", "clwvi", "clt")))
    above_lowest = 1.0e5 * float(np.sum(create_sigma_coordinate(NLEV).dsigma[:-1]))
    cover = (factor or 10.0) * area
    gain = cover * in_plume * above_lowest / constants.g
    (ice_off, all_off, clt_off), (ice_on, all_on, clt_on), (_, all_no, clt_no) = paths
    np.testing.assert_allclose(all_on - all_off, gain, rtol=1e-2)
    np.testing.assert_allclose(ice_on - ice_off, gain / 3.0, rtol=1e-2)
    np.testing.assert_allclose(clt_on - clt_off, 100.0 * cover, rtol=1e-2)
    np.testing.assert_allclose(all_no, all_off, rtol=1e-12)
    np.testing.assert_allclose(clt_no, clt_off, rtol=1e-12)


@pytest.mark.parametrize("liquid, ice", [(0.2, 0.7), (0.6, 0.3)])
def test_mpas_carried_ice_cover_is_the_published_cover(monkeypatch, liquid, ice):
    """``cloud_cam6_carried_cover``: the total cover is the larger of the carried liquid and ice covers.  The collector's
    copy of the cloud settings once lacked the switch: every feed failed and the run wrote no CMOR state means."""
    import numpy as np

    kw = dict(radiation="rrtmgp", cloud_scheme="cam6_clubb", turbulence="clubb",
              cloud_cam6_carried_cover=True)
    with monkeypatch.context() as patch:
        seen = _collector_kwargs(patch, _cfg(**kw))
    clt, = _mpas_paths(kw, cloud=(seen["cloud_config"], seen["clubb_config"]),
                       carry=(liquid, 0.0, 0.0), ice_cover=ice, want=("clt",))
    np.testing.assert_allclose(clt, 100.0 * max(liquid, ice), rtol=1e-6)


# CAM6 cloud settings of the radiation that the collector's copy may lack, and what reads them.  The collector publishes
# cloud_fraction, lwp and iwp of compute_cloud_properties, all set before any of these acts.
_NOT_PUBLISHED = {
    "cam6_do_subgrid_growth": "read by the cloud physics only (qsatfac of MG2)",
    "cam6_snow_in_rad": "adds separate snow fields; the collector counts snow itself (snow_in_radiation)",
    "cam6_snow_optics_file": "optics of that snow",
    "cam6_rad_specified_nc": "droplet number for the radius",
    "cam6_rad_prognostic_nc": "droplet and crystal numbers for the radii",
}


def test_collector_has_the_radiations_cam6_cloud_settings(monkeypatch):
    """In every AMIP deck with CAM6's clouds each ``cam6_`` setting that moves a published quantity is the same in the
    collector's copy as in the radiation's.  (A forgotten key shows once a deck sets it off its default.)"""
    from legoesm.driver.model_driver import _standalone_cloud_config
    from tests.unit.test_amip_production_cam6_faithful_deck import _AMIP, _launched

    carried, wrong = set(), {}
    for deck in sorted(_AMIP.glob("*.yaml")):
        cfg = _launched(deck)
        if cfg.cloud_scheme != "cam6_clubb":
            continue
        radiation = _standalone_cloud_config(cfg, cfg.cloud_scheme)
        with monkeypatch.context() as patch:
            output = _collector_kwargs(patch, cfg)["cloud_config"]
        names = [n for n in radiation._fields if n.startswith("cam6_") and n not in _NOT_PUBLISHED]
        bad = {n: (getattr(output, n), getattr(radiation, n)) for n in names
               if getattr(output, n) != getattr(radiation, n)}
        if bad:
            wrong[deck.name] = bad
        if output.cam6_carried_cover:
            carried.add(deck.name)
    assert not wrong, wrong
    assert carried == {"amip_production_cam6_faithful.yaml"}


def test_plume_cloud_is_asked_for_only_with_the_scheme_that_has_it(monkeypatch):
    """A clubb_mf run whose cloud scheme has no deep cloud (gray radiation runs the
    flux alone) still builds its collector."""
    run = dict(radiation="gray", turbulence="clubb", clubb_prognostic=True, clubb_mf=True)
    with monkeypatch.context() as patch:
        cloud = _collector_kwargs(patch, _cfg(**run, cloud_scheme="sundqvist"))["cloud_config"]
    assert cloud.scheme == "sundqvist" and not cloud.clubb_mf_cloud


def test_missing_snow_tracer_is_an_error_not_a_low_ice_path():
    from legoesm.driver.diagnostics import DiagnosticCollector

    with pytest.raises(KeyError, match="q_s"):
        _mpas_paths(_SNOW_RUNS[0], q_s=None)
    dc = DiagnosticCollector(nlev=1, sigma_full=[0.5], dsigma=[1.0],
                             snow_in_radiation=True)
    with pytest.raises(ValueError, match="snow tracer q_s"):
        dc._radiative_snow(None)


def test_collect_lanes_count_snow_only_when_told():
    """``DiagnosticCollector.collect`` with zero vs large snow/graupel: the
    emitted planes are identical by default, and gain exactly the snow column
    with ``snow_in_radiation``."""
    import jax.numpy as jnp
    import numpy as np

    from legoesm import constants
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.driver.diagnostics import DiagnosticCollector

    NLAT, NLON, NLEV = 36, 72, 8

    def _run(q_s, q_g, snow_in_radiation=False):
        coll = DiagnosticCollector(
            nlev=NLEV, sigma_full=np.linspace(0.06, 0.97, NLEV),
            dsigma=np.full(NLEV, 1.0 / NLEV), experiment_id="amip",
            monthly_means=True, cmip_output=True, n_days=30,
            cmip_resolution_deg=5.0, start_year=1979,
            snow_in_radiation=snow_in_radiation)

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

    counted = _run(jnp.full((NLAT, NLON, NLEV), 5.0e-4),
                   jnp.full((NLAT, NLON, NLEV), 2.0e-4), snow_in_radiation=True)
    for k in ("clivi", "clwvi"):
        np.testing.assert_allclose(
            counted[k] - dry[k], 5.0e-4 * 101325.0 / constants.g, rtol=1e-4)
