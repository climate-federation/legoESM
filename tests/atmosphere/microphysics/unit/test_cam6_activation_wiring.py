"""CAM6 prescribed-aerosol droplet activation wired into the MPAS lane
(user decisions 2026-10-24): monthly records held two at a time and reloaded
when the bracket moves, linear time interpolation every step, activation
(microp_aero_run) immediately before the microphysics, CLUBB's w'^2 / Kh and
CAM's CLDO carried in the physics state.  x64.
"""
from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_cirrus_aerosol as CA  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_dropmixnuc as D  # noqa: E402
from legoesm.atmosphere.physics.microphysics.cam6_modal_aerosol import MAM4_SPECIES  # noqa: E402


def test_trop_cloud_top_lev_is_press_lim_idx_top():
    pref = np.array([50.0, 100.0, 150.0, 300.0])
    assert C.trop_cloud_top_lev(pref, 100.0) == 2        # strict >, ref_pres.F90:155
    assert C.trop_cloud_top_lev(pref, 10.0) == 0
    assert C.trop_cloud_top_lev(pref, 1000.0) == 4       # none: pver (k_lim = pver+1, 1-based)


def _fake_records(nlevf, ncol, scale=1.0):
    fields = ("PS",) + C.PPE_SPECIES_FIELDS + C.PPE_NUMBER_FIELDS
    out = {}
    for i, v in enumerate(fields):
        if v == "PS":
            out[v] = np.full((2, ncol), 1.0e5)
        else:
            base = (i + 1) * scale * np.linspace(1.0, 2.0, nlevf)[None, :, None]
            out[v] = np.concatenate([base, 3.0 * base]) * np.ones((2, nlevf, ncol))
    return out


def test_bracket_reloads_only_when_the_months_change(monkeypatch):
    calls = []

    def load(data_dir, months, lon_w, lat_w, fields=None):
        calls.append(months)
        return _fake_records(4, 3)
    monkeypatch.setattr(C, "load_bracket_records", load)
    t0 = C.CLIM_RECORD_TIMES[0]                          # Jan 16 00:00
    held, f1 = C.cam6_aerosol_forcing("d", t0 - 2.0, None, None)
    held2, f2 = C.cam6_aerosol_forcing("d", t0 - 1.0, None, None, held=held)
    assert calls == [(11, 0)] and held2 is held          # Dec->Jan, no reload
    held3, f3 = C.cam6_aerosol_forcing("d", t0 + 1.0, None, None, held=held2)
    assert calls == [(11, 0), (0, 1)]
    for t, f, (n, np1) in ((t0 - 2.0, f1, (11, 0)), (t0 + 1.0, f3, (0, 1))):
        want = C.time_fact1(C.CLIM_RECORD_TIMES[n], C.CLIM_RECORD_TIMES[np1], t, C.NOLEAP_ONE_YR)
        assert float(f["fact1"]) == float(want)
    assert 0.0 < float(f2["fact1"]) < float(f1["fact1"]) < 1.0   # moves toward January


def test_aerosol_at_model_levels_is_interpolate_to_model_per_field():
    ncol, nlev, nlevf = 3, 5, 4
    recs = {k: jnp.asarray(v) for k, v in _fake_records(nlevf, ncol).items()}
    aer = {"rec": {k: v for k, v in recs.items() if k != "PS"}, "PS": recs["PS"],
           "fact1": jnp.asarray(0.25)}
    hyam = np.zeros(nlevf)
    hybm = np.linspace(0.1, 0.9, nlevf)
    setup = C.Cam6AerosolActivation(None, hyam, hybm, 1.0e5, 0, 1)
    pmid = jnp.linspace(5.0e3, 9.5e4, nlev)[None, :] * jnp.ones((ncol, 1))
    num, mass = C.aerosol_at_model_levels(aer, setup, pmid)
    assert num.shape == (4, ncol, nlev) and [m.shape[0] for m in mass] == [len(s) for s in MAM4_SPECIES]
    r = recs["dst_a3"]
    want = C.interpolate_to_model(r[0].T, r[1].T, recs["PS"][0], recs["PS"][1], 0.25,
                                  hyam, hybm, 1.0e5, pmid)
    np.testing.assert_array_equal(np.asarray(mass[2][0]), np.asarray(want))   # coarse: dst first
    r = recs["num_a2"]
    want = C.interpolate_to_model(r[0].T, r[1].T, recs["PS"][0], recs["PS"][1], 0.25,
                                  hyam, hybm, 1.0e5, pmid)
    np.testing.assert_array_equal(np.asarray(num[1]), np.asarray(want))


def _year_file(tmp_path, drop=None, ncol=3, nlevf=4):
    r = np.random.default_rng(0)
    z = {k: r.uniform(1.0, 9.0, (12, nlevf, ncol)) for k in CA.activation_fields("droplets") if k != drop}
    z.update(PS=r.uniform(9.0e4, 1.0e5, (12, ncol)), hyam=np.zeros(nlevf), hybm=np.linspace(0.1, 0.9, nlevf),
             P0=np.array(1.0e5), date=np.array(C.CAM_CLIM_DATES))
    np.savez(tmp_path / "year.npz", **z)
    return str(tmp_path / "year.npz"), z


@pytest.mark.parametrize("day", [3.0, 100.0, 181.0, 364.0])
def test_one_cam6_year_on_the_cells_equals_the_climatology_route(tmp_path, monkeypatch, day):
    """cam6_activation_aerosol_file against cam6_aerosol_dir holding the same numbers: the same aerosol, bit for bit."""
    path, z = _year_file(tmp_path)
    monkeypatch.setattr(C, "load_bracket_records", lambda data_dir, months, lon_w, lat_w, fields=None: {
        k: z[k][list(months)] for k in ("PS",) + CA.ACTIVATION_FIELDS})
    f = CA.load_activation_setup(path, 1)
    setup = C.Cam6AerosolActivation(None, f.hyam, f.hybm, f.p0, f.top_lev, 1)
    pmid = jnp.linspace(5.0e3, 9.5e4, 5)[None, :] * jnp.ones((3, 1))
    _, want = C.cam6_aerosol_forcing("d", day, None, None)
    held, got = CA.cirrus_aerosol_forcing(path, f, day, fields=CA.ACTIVATION_FIELDS, suffix="")
    for a, b in zip(jax.tree.leaves(C.aerosol_at_model_levels(got, setup, pmid)),
                    jax.tree.leaves(C.aerosol_at_model_levels(want, setup, pmid))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    _, part = CA.cirrus_aerosol_forcing(path, f, day, cells=np.array([2, 0]), fields=CA.ACTIVATION_FIELDS, suffix="")
    np.testing.assert_array_equal(np.asarray(part["rec"]["num_a2"]), np.asarray(got["rec"]["num_a2"])[..., [2, 0]])


def test_activation_file_must_hold_every_field(tmp_path):
    path, _ = _year_file(tmp_path, drop="num_a2")
    with pytest.raises(ValueError, match="num_a2"):
        CA.load_activation_setup(path, 1)
    path, _ = _year_file(tmp_path, drop="num_c3")
    CA.load_activation_setup(path, 1)                                  # not read with cloudborne "zero"
    with pytest.raises(ValueError, match="num_c3"):
        CA.load_activation_setup(path, 1, CA.activation_fields("droplets"))


def test_share_of_the_modes_in_the_particles_inside_droplets():
    """Sum 1; the file's own proportions where it has droplets; accumulation mode alone where it has none."""
    nlevf, ncol = 4, 2
    c = np.array([8.0e6, 1.0e6, 0.6e6, 0.4e6])[:, None, None, None] * np.ones((4, 2, nlevf, ncol))
    c[..., 1] = 0.0                                                    # second column: no droplets on file
    aer = {"rec": {k: jnp.asarray(c[m]) for m, k in enumerate(C.CLOUDBORNE_NUMBER_FIELDS)},
           "PS": jnp.full((2, ncol), 1.0e5), "fact1": jnp.asarray(0.3)}
    setup = C.Cam6AerosolActivation(None, np.zeros(nlevf), np.linspace(0.1, 0.9, nlevf), 1.0e5, 0, 1, True)
    s = np.asarray(C.cloudborne_mode_share(aer, setup, jnp.linspace(5.0e3, 9.5e4, 5)[None, :] * jnp.ones((ncol, 1))))
    np.testing.assert_allclose(s.sum(0), 1.0, rtol=1e-14)
    np.testing.assert_allclose(s[:, 0], np.array([0.8, 0.1, 0.06, 0.04])[:, None] * np.ones(5), rtol=1e-6)
    np.testing.assert_array_equal(s[:, 1], np.array([1.0, 0.0, 0.0, 0.0])[:, None] * np.ones(5))


def test_aerosol_file_cells_serial_partition_and_wrong_mesh(tmp_path):
    from types import SimpleNamespace as NS
    from legoesm.driver.model_driver import ModelDriver
    path, _ = _year_file(tmp_path, ncol=6)

    def go(ncol, vl=None, path=path, order=slice(None)):
        me = NS(config=NS(cam6_activation_aerosol_file=path), _voronoi_layout=vl,
                _owned_p_s_and_lat=lambda: (np.zeros(ncol), lat[order].astype(np.float32)),
                _owned_lon=lambda: lon[order].astype(np.float32))
        return ModelDriver._aerosol_file_cells(me, "cam6_activation_aerosol_file")
    lat, lon = np.linspace(-1.2, 1.2, 6), np.linspace(0.0, 6.0, 6)
    part = lambda n: NS(partition=NS(local_cells=[4, 5, 0], nCells_global=n))  # noqa: E731
    assert go(6) is None
    np.testing.assert_array_equal(go(3, part(6)), [4, 5, 0])
    for bad in ((5, None), (3, part(7)), (2, part(6))):
        with pytest.raises(ValueError, match="cam6_activation_aerosol_file has 6 cells"):
            go(*bad)
    there = str(tmp_path / "there.npz")
    np.savez(there, **dict(np.load(path)), lat_cell=lat, lon_cell=lon)
    assert go(6, path=there) is None
    np.testing.assert_array_equal(go(3, part(6), there, [4, 5, 0]), [4, 5, 0])
    for args in ((6, None, there, [1, 0, 2, 3, 4, 5]), (3, part(6), there, [5, 4, 0])):  # the right number, another order
        with pytest.raises(ValueError, match="another mesh or order"):
            go(*args)


def test_activation_file_config_and_cli():
    from legoesm.driver.config import ExperimentConfig
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    assert ExperimentConfig._field_defaults["cam6_activation_aerosol_file"] is None
    assert ExperimentConfig._field_defaults["cam6_activation_cloudborne"] == "zero"
    parser = build_arg_parser()
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison", "--morrison-prognostic-droplet-number",
        "--cam6-aerosol-dir", "/x", "--cam6-activation-aerosol-file", "y.npz",
        "--cam6-activation-cloudborne", "droplets"]), parser))
    assert c.cam6_activation_aerosol_file == "y.npz" and c.cam6_activation_cloudborne == "droplets"
    with pytest.raises(ValueError, match="needs cam6_activation_aerosol_file"):
        c._replace(cam6_activation_aerosol_file=None).validate_strict()
    with pytest.raises(ValueError, match="cam6_activation_cloudborne='some'"):
        c._replace(cam6_activation_cloudborne="some").validate_strict()
    for kw in ({"morrison_prognostic_droplet_number": False}, {"morrison_droplet_activation": "cam6_bulk"}):
        with pytest.raises(ValueError, match="cam6_activation_aerosol_file is read only with"):
            c._replace(**kw).validate_strict()


def test_turbulence_publishes_the_activation_inputs():
    from legoesm.atmosphere.physics.turbulence import integration as ti
    from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
    z = jnp.zeros((2, 3))
    out = TurbulenceOutput(*([z] * 4), Km=z, Kh=z, shflx=z[:, 0], lhflx=z[:, 0],
                           ustar=z[:, 0], h_pbl=z[:, 0], wp2_iface=jnp.ones((2, 4)),
                           Kh_iface=2.0 * jnp.ones((2, 4)))
    u = ti._carry_update_with_cloud_fraction("tke", None, out)
    assert float(u["clubb_wp2_iface"][0, 0]) == 1.0 and float(u["clubb_kh_iface"][0, 0]) == 2.0
    u = ti._carry_update_with_cloud_fraction("tke", None, out._replace(wp2_iface=None, Kh_iface=None))
    assert "clubb_wp2_iface" not in u and "clubb_kh_iface" not in u


def test_experiment_config_cli_and_threading():
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    d = ExperimentConfig._field_defaults
    assert d["morrison_prognostic_droplet_number"] is False and d["cam6_aerosol_dir"] is None
    assert MorrisonConfig().prognostic_droplet_number is False
    cfg = ExperimentConfig(microphysics="morrison", morrison_prognostic_droplet_number=True)
    assert thread_morrison_scalars(cfg, "morrison", MorrisonConfig()).prognostic_droplet_number
    with pytest.raises(ValueError, match="needs cam6_aerosol_dir"):
        cfg.validate_strict()
    parser = build_arg_parser()
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--morrison-prognostic-droplet-number", "--cam6-aerosol-dir", "/x"]), parser))
    assert c.morrison_prognostic_droplet_number is True and c.cam6_aerosol_dir == "/x"
    c = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical"]), parser))
    assert c.morrison_prognostic_droplet_number is False and c.cam6_aerosol_dir is None


def test_production_deck_selects_droplet_numbers():
    from scripts.run.run_amip import build_arg_parser
    from legoesm.driver.run_config_yaml import load_yaml_config
    # Production = aerosol-diagnosed droplet number (user 2026-11-01, #2216);
    # the prognostic number is the non-default arm deck.
    keys = load_yaml_config("config/amip/amip_production.yaml", build_arg_parser())
    assert keys["morrison_prognostic_droplet_number"] is False
    assert keys["cam6_aerosol_dir"] == "/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/cam6_optics"
    assert keys["aerosol_ccn"] is True
    keys = load_yaml_config("config/amip/amip_production_prognostic_nc.yaml",
                            build_arg_parser())
    assert keys["morrison_prognostic_droplet_number"] is True
    assert keys["cam6_aerosol_dir"] == "/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/cam6_optics"
    assert keys["aerosol_ccn"] is False


def test_factory_refuses_without_the_activation_setup():
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    # relvar_from_clubb=True: the unset mg law resolves to kk2000_cam6, whose
    # relvar guard would otherwise raise before the activation guards.
    kw = dict(cloud_config=CloudConfig(scheme="cam6_clubb"), clubb_config=CLUBBConfig(),
              relvar_from_clubb=True)
    on = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(
        warm_rain_incloud=True, prognostic_droplet_number=True))
    with pytest.raises(ValueError, match="cam6_activation"):
        make_microphysics_physics(on, "mpas", 60.0, **kw)
    no_incloud = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(
        prognostic_droplet_number=True))
    with pytest.raises(ValueError, match="needs warm_rain_incloud=True"):
        make_microphysics_physics(no_incloud, "mpas", 60.0, cam6_activation=object(), **kw)
    off = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_incloud=True))
    with pytest.raises(ValueError, match="read only under"):
        make_microphysics_physics(off, "mpas", 60.0, cam6_activation=object(), **kw)


def test_mg_preset_never_overwrites_an_explicit_ice_to_snow_choice():
    """User decision 2026-10-24, 1a."""
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.microphysics.morrison import resolve_morrison_flavor
    assert MorrisonConfig().ice_to_snow_scheme is None
    r = lambda **k: resolve_morrison_flavor(MorrisonConfig(**k)).ice_to_snow_scheme
    assert r(morrison_flavor="mg") == "mg_ferrier"
    assert r(morrison_flavor="mg", ice_to_snow_scheme="mg_ferrier") == "mg_ferrier"
    assert r(morrison_flavor="sam") == "m2005_autoconv"
    assert r(morrison_flavor="sam", ice_to_snow_scheme="heuristic") == "heuristic"
    for bad in ("m2005_autoconv", "heuristic"):
        with pytest.raises(ValueError, match="morrison_flavor='mg'"):
            r(morrison_flavor="mg", ice_to_snow_scheme=bad)


def _lane(n=2, module_checkpoint=True, **micro):
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    from tests.atmosphere.hydrostatic.unit.test_cam6_dropmixnuc_oracle import _parse
    cfg = PhysicsConfig(
        module_checkpoint=module_checkpoint,
        radiation=RadiationConfig(scheme="none", cloud_config=CloudConfig(scheme="cam6_clubb")),
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="clubb", liquid_partition=True,
                                    clubb=CLUBBConfig(prognostic=True)),
        microphysics=MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(
            warm_rain_scheme="kk2000_cam6", warm_rain_incloud=True,
            liquid_from_closure=True, prognostic_droplet_number=True, **micro)))
    nlevf = 4
    setup = C.Cam6AerosolActivation(_parse()[2], np.zeros(nlevf), np.linspace(0.05, 1.0, nlevf),
                                    1.0e5, 0, 40)
    return make_physics(cfg, model_type="mpas", dt=600.0, cld_macmic_num_steps=n,
                        cam6_activation=setup), cfg, nlevf


def _moist_mg2_state():
    sys.path.insert(0, "tests/unit")
    from test_physics_macmic import _moist_setup
    mesh, sigma, state = _moist_setup()
    tr = dict(state.tracers)
    for k, v in (("N_s", 0.0), ("N_c", 5.0e7), ("N_i", 0.0), ("N_r", 0.0)):
        tr[k] = state.T.replace(data=jnp.full_like(state.T.data, v), name=k)
    # ice-supersaturated cloud ice on the top half: CAM6 aist > 0 there, so the
    # cloud (ast) and with it CLDO are non-zero
    ncol, nlev = state.T.data.shape
    top = (jnp.arange(nlev) < nlev // 2)[None, :] * jnp.ones((ncol, 1))
    tr["q_i"] = state.T.replace(data=1.0e-5 * top, name="q_i")
    tr["q_v"] = tr["q_v"].replace(data=jnp.maximum(tr["q_v"].data, 2.0e-3 * top))
    return mesh, sigma, state._replace(tracers=tr)


def _forcing(ncol, nlevf, scale=1.0):
    recs = {k: jnp.asarray(v) for k, v in _fake_records(nlevf, ncol).items()}
    rec = {k: 1.0e-10 * scale * v if not k.startswith("num") else 1.0e8 * scale * v
           for k, v in recs.items() if k != "PS"}
    return {"cam6_aerosol": {"rec": rec, "PS": recs["PS"], "fact1": jnp.asarray(0.5)}}


def test_activation_runs_before_microphysics_with_carried_inputs(monkeypatch):
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.turbulence import integration as ti
    acts, micro_kw, published = [], [], []
    real_act, real_micro = D.cam6_microp_aero_npccn, mi.morrison_microphysics
    real_upd = ti._carry_update_with_cloud_fraction

    def act(*a, **k):
        out = real_act(*a, **k)
        acts.append(dict(wp2=np.asarray(a[8]), kvh=np.asarray(a[9]), ast=np.asarray(a[10]),
                         cldo=np.asarray(a[11]), dt=a[12], npccn=np.asarray(out)))
        return out

    def micro(*a, **k):
        micro_kw.append({kk: np.asarray(v) for kk, v in k.items() if kk in ("npccn", "cloud_fraction")})
        return real_micro(*a, **k)

    def upd(f, v, out):
        published.append((np.asarray(out.wp2_iface), np.asarray(out.Kh_iface)))
        return real_upd(f, v, out)
    monkeypatch.setattr(mi, "cam6_microp_aero_npccn", act)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(ti, "_carry_update_with_cloud_fraction", upd)
    # the spies read concrete values: no module remat (it traces its body)
    fn, cfg, nlevf = _lane(module_checkpoint=False)
    mesh, sigma, state = _moist_mg2_state()
    ncol, nlev = state.T.data.shape
    ps = init_physics_state(ncol, nlev, cfg)
    _, ps_out = fn(state, mesh, sigma, phys_state=ps, forcing=_forcing(ncol, nlevf))
    assert len(acts) == len(micro_kw) == len(published) == 2
    assert np.all(acts[0]["cldo"] == 0.0)                              # CAM cold start
    assert np.any(acts[1]["cldo"] > 0.0)                               # a cloud to carry
    np.testing.assert_array_equal(acts[1]["cldo"], micro_kw[0]["cloud_fraction"])  # CLDO = ast
    np.testing.assert_array_equal(np.asarray(ps_out.cloud_fraction_old), micro_kw[1]["cloud_fraction"])
    for a, m, (wp2, kh) in zip(acts, micro_kw, published):
        np.testing.assert_array_equal(a["ast"], m["cloud_fraction"])
        np.testing.assert_array_equal(a["wp2"], wp2)                    # same macmic sub-step
        np.testing.assert_array_equal(a["kvh"], kh)
        assert a["dt"] == 300.0
        assert np.all(np.isfinite(a["npccn"])) and np.any(a["npccn"] != 0.0)
        # per kg -> per m^3 by a positive density: same zeros and signs
        np.testing.assert_array_equal(np.sign(m["npccn"]), np.sign(a["npccn"]))


@pytest.mark.parametrize("on", [False, True])
def test_air_density_the_microphysics_gets(on, monkeypatch):
    """MG2 computes p/(R_d T) without the vapour (micro_mg2_0.F90:886); with it the layer
    keeps its mass, rho dz g = dp.  Off: the density with the vapour, as before."""
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    seen, real = [], mi.morrison_microphysics
    monkeypatch.setattr(mi, "morrison_microphysics", lambda *a, **k: (seen.append([np.asarray(x) for x in (a[0], a[1], *a[3:7])]), real(*a, **k))[1])
    fn, cfg, nlevf = _lane(module_checkpoint=False, mg2_cam_inputs=on)
    mesh, sigma, state = _moist_mg2_state()
    ncol, nlev = state.T.data.shape
    fn(state, mesh, sigma, phys_state=init_physics_state(ncol, nlev, cfg), forcing=_forcing(ncol, nlevf))
    assert len(seen) == 2
    for T, q_v, p, ph, rho, dz in seen:
        dry = p / (constants.R_d * T)
        if on:
            np.testing.assert_allclose(rho, dry, rtol=1e-14)
            np.testing.assert_allclose(rho * dz * constants.g, np.diff(ph, axis=1), rtol=1e-13)
        else:
            assert q_v.max() > 1e-3 and np.all(rho[q_v > 1e-3] < dry[q_v > 1e-3] * (1 - 5e-4))


def test_mg2s_own_density_and_a_coordinate_with_its_own_do_not_mix():
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    fn, cfg, nlevf = _lane(module_checkpoint=False, mg2_cam_inputs=True)
    mesh, sigma, state = _moist_mg2_state()
    ncol, nlev = state.T.data.shape

    class Own:
        column_rho_dz = (jnp.ones_like(state.T.data), jnp.ones_like(state.T.data))
        __getattr__ = lambda self, k: getattr(sigma, k)  # noqa: E731
    with pytest.raises(ValueError, match="own air density"):
        fn(state, mesh, Own(), phys_state=init_physics_state(ncol, nlev, cfg), forcing=_forcing(ncol, nlevf))


@pytest.mark.parametrize("hold", [False, True])
def test_gradient_through_the_aerosol_is_finite_and_nonzero(hold, monkeypatch):
    """Growing cloud (cldn > cldo): activation, not decay, sets npccn, so the
    droplet source carries the aerosol's gradient.  With ``hold`` the activation
    gets as many particles inside droplets as there are droplets."""
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.microphysics.integration import cam6_activation_npccn
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from tests.atmosphere.hydrostatic.unit.test_cam6_dropmixnuc_oracle import _parse
    fn, cfg, nlevf = _lane()
    _, sigma, state = _moist_mg2_state()
    ncol, nlev = state.T.data.shape
    setup = C.Cam6AerosolActivation(_parse()[2], np.zeros(nlevf), np.linspace(0.05, 1.0, nlevf),
                                    1.0e5, 0, 40, hold)
    ps = init_physics_state(ncol, nlev, cfg)._replace(
        clubb_wp2_iface=jnp.full((ncol, nlev + 1), 0.5), clubb_kh_iface=jnp.full((ncol, nlev + 1), 10.0))
    p_s = state.p_s.data
    T = state.T.data
    q = {k: state.tracers[k].data for k in ("q_v", "q_c", "q_i", "N_c")}
    pf, ph = sigma.pressure_at_full(p_s), sigma.pressure_at_half(p_s)

    def f(s, nc=q["N_c"]):
        forcing = _forcing(ncol, nlevf, s)
        if hold:
            rec = forcing["cam6_aerosol"]["rec"]
            rec.update({c: rec[a] for c, a in zip(C.CLOUDBORNE_NUMBER_FIELDS, C.PPE_NUMBER_FIELDS)})
        return jnp.sum(cam6_activation_npccn(T, q["q_v"], pf, ph, nc, q["q_c"], q["q_i"],
                                             jnp.full_like(T, 0.5), ps, forcing, setup, 300.0))

    g = float(jax.grad(f)(1.0))
    assert np.isfinite(g) and g > 0.0          # more aerosol activates more droplets
    g = np.asarray(jax.grad(f, argnums=1)(1.0, q["N_c"]))
    assert np.isfinite(g).all() and (g != 0.0).any()
    seen, real = [], D.cam6_microp_aero_npccn
    monkeypatch.setattr(mi, "cam6_microp_aero_npccn", lambda *a: (seen.append(a[-1]), real(*a))[1])
    f(1.0)
    if hold:
        np.testing.assert_allclose(np.asarray(seen[0].sum(0)), np.asarray(q["N_c"]), rtol=1e-14)
    else:
        assert seen == [None]
