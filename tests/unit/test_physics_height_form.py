"""physics_height_form: CAM finite-volume heights for the CAM schemes.

``cam_fv`` is CAM ``geopotential.F90::geopotential_t`` with ``dycore_is('LR')``
(cam_cesm2_1_rel_60, lines 190-209).  The oracle here is an independent
level-by-level transcription of that Fortran loop.
"""
from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics import _shared  # noqa: E402
from legoesm.atmosphere.physics._shared import (  # noqa: E402
    cam_fv_heights, compute_heights_from_sigma, compute_layer_dz, compute_rho,
    heights_from_layer_dz, layer_mass_density)
from legoesm.grids.vertical import make_cam6_l32_levels  # noqa: E402

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _columns():
    """CAM L32 columns from 520 to 1035 hPa surface pressure, moist tropics to dry poles."""
    coord = make_cam6_l32_levels()
    ps = jnp.asarray(np.linspace(52000.0, 103500.0, 7))
    ph = jnp.asarray(coord.pressure_at_half(ps)).reshape(7, -1)
    pf = jnp.asarray(coord.pressure_at_full(ps)).reshape(7, -1)
    s = pf / 1.0e5
    warm = jnp.linspace(0.0, 1.0, 7)[:, None]
    T = jnp.maximum(195.0 + 20.0 * warm, (255.0 + 45.0 * warm) * s ** 0.19)
    q = (0.001 + 0.019 * warm) * s ** 3
    return T, q, pf, ph


def _fortran_fv(T, q, ph):
    """geopotential_t, fvdyn branch, level loop as in the Fortran (k = pver..1)."""
    T, q, ph = (np.asarray(a, np.float64) for a in (T, q, ph))
    ncol, pver = T.shape
    zvir = constants.R_v / constants.R_d - 1.0
    rog = constants.R_d / constants.g
    zi = np.zeros((ncol, pver + 1))
    zm = np.zeros((ncol, pver))
    for k in range(pver - 1, -1, -1):
        for i in range(ncol):
            hkl = np.log(ph[i, k + 1]) - np.log(ph[i, k])
            hkk = 1.0 - ph[i, k] * hkl * (1.0 / (ph[i, k + 1] - ph[i, k]))
            tv = T[i, k] * (1.0 + zvir * q[i, k])
            zm[i, k] = zi[i, k + 1] + rog * tv * hkk
            zi[i, k] = zi[i, k + 1] + rog * tv * hkl
    return zm, zi


def test_cam_fv_matches_the_fortran_loop_and_a_planted_error_is_seen():
    T, q, _, ph = _columns()
    zm, zi = _fortran_fv(T, q, ph)
    z_full, z_half = compute_heights_from_sigma(T, ph, q, form="cam_fv")
    np.testing.assert_allclose(z_full, zm, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(z_half, zi, rtol=1e-13, atol=1e-300)
    # jit parity
    zj, hj = jax.jit(lambda *a: cam_fv_heights(*a))(T, ph, q)
    np.testing.assert_allclose(zj, z_full, rtol=1e-14)
    np.testing.assert_allclose(hj, z_half, rtol=1e-14, atol=1e-300)
    # non-vacuity: the default form, and the FV interfaces with midpoint full
    # levels, are both outside the tolerance
    d_full, d_half = compute_heights_from_sigma(T, ph, q)
    for wrong_full, wrong_half in ((d_full, d_half),
                                   (0.5 * (z_half[:, 1:] + z_half[:, :-1]), z_half)):
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(wrong_full, zm, rtol=1e-13, atol=0.0)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(d_half, zi, rtol=1e-13, atol=1e-300)


def test_default_form_is_the_unchanged_pressure_thickness_form():
    T, q, _, ph = _columns()
    a = compute_heights_from_sigma(T, ph, q)
    b = compute_heights_from_sigma(T, ph, q, form="pressure_thickness")
    c = heights_from_layer_dz(compute_layer_dz(T, ph, q))
    for x, y, z in zip(a, b, c):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(z))
        np.testing.assert_array_equal(np.asarray(y), np.asarray(z))
    with pytest.raises(ValueError, match="height form must be one of"):
        compute_heights_from_sigma(T, ph, q, form="fv")


def test_geometry_and_the_layer_mass_each_form_conserves():
    T, q, _, ph = _columns()
    z_full, z_half = cam_fv_heights(T, ph, q)
    dz = z_half[:, :-1] - z_half[:, 1:]
    assert bool(jnp.all(dz > 0)) and bool(jnp.all(z_half[:, -1] == 0))
    # pressure-weighted mean height sits below the midpoint of its interfaces
    assert bool(jnp.all((z_full > z_half[:, 1:]) & (z_full < 0.5 * (z_half[:, :-1] + z_half[:, 1:]))))
    mass = (ph[:, 1:] - ph[:, :-1]) / constants.g
    # CAM's CLUBB density on these depths carries the layer mass exactly ...
    rho_cam = layer_mass_density(ph, z_half)
    assert bool(jnp.all(rho_cam > 0))
    np.testing.assert_allclose(rho_cam * dz, mass, rtol=1e-15)
    # ... the equation-of-state density does so only on the default depths, and
    # there only at the arithmetic mid pressure (the production columns' p_full)
    rho_eos = compute_rho(T, 0.5 * (ph[:, 1:] + ph[:, :-1]), q_v=q)
    np.testing.assert_allclose(rho_eos * compute_layer_dz(T, ph, q), mass, rtol=1e-12)
    gap = np.abs(np.asarray(rho_eos * dz / mass) - 1.0)
    assert gap.max() > 1e-3, gap.max()   # why the CLUBB host switches density with the form
    print("EOS density on cam_fv depths, layer-mass error per level (max over columns):",
          np.array2string(gap.max(0), precision=2))


def test_gradient_through_cam_fv_is_finite_and_checked():
    from jax.test_util import check_grads
    T, q, _, ph = _columns()
    f = lambda t, qq: jnp.sum(cam_fv_heights(t, ph, qq)[0])  # noqa: E731
    g = jax.grad(f)(T, q)
    assert bool(jnp.all(jnp.isfinite(g))) and bool(jnp.all(g > 0))
    check_grads(f, (T, q), order=2, modes=["rev"], rtol=1e-6)


def test_zm_column_geometry_and_kernel_follow_the_form():
    from legoesm.atmosphere.physics.convection.mass_flux import compute_column_geometry
    T, q, pf, ph = _columns()
    dz, rho, z = compute_column_geometry(T, pf, ph, q_v=q, height_form="cam_fv")
    z_full, z_half = cam_fv_heights(T, ph, q)
    np.testing.assert_array_equal(np.asarray(z), np.asarray(z_full))
    np.testing.assert_array_equal(np.asarray(dz), np.asarray(z_half[:, :-1] - z_half[:, 1:]))
    d0, r0, z0 = compute_column_geometry(T, pf, ph, q_v=q)
    np.testing.assert_array_equal(np.asarray(rho), np.asarray(r0))   # density is not the form's
    np.testing.assert_array_equal(np.asarray(d0), np.asarray(compute_layer_dz(T, ph, q)))
    assert float(jnp.max(jnp.abs(z - z0))) > 1.0
    with pytest.raises(ValueError, match="height form must be one of"):
        compute_column_geometry(T, pf, ph, q_v=q, height_form="se")


def test_zm_kernel_receives_the_selected_heights(monkeypatch):
    from legoesm.atmosphere.physics.convection import zhang_mcfarlane as zmod
    T, q, pf, ph = _columns()
    seen = {}

    class _Stop(Exception):
        pass

    def spy(t, qh, p_full, p_half, z, zf, *a, **k):
        seen.update(z=np.asarray(z), zf=np.asarray(zf))
        raise _Stop

    monkeypatch.setattr(zmod, "zm_convr", spy)
    u = jnp.zeros_like(T)
    for form in ("cam_fv", "pressure_thickness"):
        with pytest.raises(_Stop):
            zmod.zhang_mcfarlane_convection(
                T, q, pf, ph, u, u, jnp.zeros_like(T), 1800.0,
                land_frac=jnp.zeros(T.shape[0]), pblh=jnp.full(T.shape[0], 800.0),
                height_form=form)
        qf = jnp.maximum(q, zmod.Q_MIN_VAPOR)
        want_z, want_zf = compute_heights_from_sigma(T, ph, qf, form=form)
        np.testing.assert_allclose(seen["z"], want_z, rtol=1e-13)
        np.testing.assert_allclose(seen["zf"], want_zf, rtol=1e-13, atol=1e-9)


def _spy_forms(monkeypatch, module, name):
    forms = []
    real = getattr(module, name)

    def spy(*a, **k):
        forms.append(k.get("form", "pressure_thickness"))
        return real(*a, **k)

    monkeypatch.setattr(module, name, spy)
    return forms


def test_form_drag_bridge_uses_the_selected_heights(monkeypatch):
    from legoesm.atmosphere.physics import tofd
    from legoesm.grids.voronoi import create_voronoi_mesh, reconstruct_cell_velocity
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.core.precision import set_policy, PrecisionPolicy
    set_policy(PrecisionPolicy.fp64())
    mesh = create_voronoi_mesh(1, lloyd_iterations=5)
    mesh = mesh._replace(tofd_sgh30=40.0 + 120.0 * jnp.cos(mesh.latCell) ** 2)
    sig = make_cam6_l32_levels()
    s = held_suarez_init_mpas(mesh, sig, seed=42)
    s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), s)
    shape = s.u.data.shape
    s = s._replace(u=s.u.replace(
        data=7.0 * jnp.sin(jnp.arange(np.prod(shape)).reshape(shape) * 0.71) + 2.0))
    dt = 1800.0
    forms = _spy_forms(monkeypatch, tofd, "compute_heights_from_sigma")
    fv = tofd.make_tofd_physics(dt, height_form="cam_fv")(s, mesh, sig)
    default = tofd.make_tofd_physics(dt)(s, mesh, sig)
    assert forms == ["cam_fv", "pressure_thickness"]
    ph = sig.pressure_at_half(s.p_s.data)
    z, _ = cam_fv_heights(s.T.data, ph, jnp.zeros_like(s.T.data))
    u, v = reconstruct_cell_velocity(s.u.data, mesh)
    du, _, _, _ = tofd.tofd_column_step(u, v, z, mesh.tofd_sgh30, dt, tofd.TOFDParameters())
    assert float(jnp.max(jnp.abs(fv.du_dt.data - default.du_dt.data))) > 0.0
    assert bool(jnp.all(jnp.isfinite(fv.du_dt.data))) and float(jnp.max(jnp.abs(du))) > 0.0


def _factories():
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import make_gwd_physics
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    return {  # name -> (make(scheme, model_type, form), audited scheme, unaudited scheme)
        "convection": (lambda s, mt, f: make_convection_physics(
            ConvectionConfig(scheme=s), mt, 1800.0, height_form=f), "zhang_mcfarlane", "kuo"),
        "turbulence": (lambda s, mt, f: make_turbulence_physics(
            TurbulenceConfig(scheme=s), mt, 1800.0, height_form=f), "clubb", "louis"),
        "gwd": (lambda s, mt, f: make_gwd_physics(
            GravityWaveDragConfig(scheme=s), mt, 1800.0, height_form=f), "mcfarlane", "lindzen"),
        "microphysics": (lambda s, mt, f: make_microphysics_physics(
            MicrophysicsConfig(scheme=s), mt, 1800.0, height_form=f), "kessler", None),
    }


@pytest.mark.parametrize("factory", ["convection", "turbulence", "gwd", "microphysics"])
def test_factories_refuse_unknown_forms_other_lanes_and_unaudited_schemes(factory):
    make, audited, unaudited = _factories()[factory]
    for mt in ("hydrostatic", "nonhydrostatic", "spectral_pe"):
        with pytest.raises(ValueError, match="wired on the MPAS lane only"):
            make(audited, mt, "cam_fv")
    for mt in ("mpas", "hydrostatic"):
        with pytest.raises(ValueError, match="height form must be one of"):
            make(audited, mt, "fv")
    if unaudited is not None:
        with pytest.raises(ValueError, match="is audited for"):
            make(unaudited, "mpas", "cam_fv")
        assert callable(make(unaudited, "mpas", "pressure_thickness"))
    assert callable(make(audited, "mpas", "cam_fv"))


def test_form_drag_factory_refuses_an_unknown_form():
    from legoesm.atmosphere.physics.tofd import make_tofd_physics
    with pytest.raises(ValueError, match="height form must be one of"):
        make_tofd_physics(1800.0, height_form="fv")


class _ZeroTop:
    """A vertical coordinate whose top interface is at 0 Pa."""

    def pressure_at_half(self, p_s):
        return jnp.asarray(p_s)[..., None] * jnp.linspace(0.0, 1.0, 6)


def test_zero_top_coordinate_is_refused_before_any_height_is_built():
    from legoesm.atmosphere.physics._shared import require_positive_top_pressure
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    with pytest.raises(ValueError, match="positive top interface pressure"):
        require_positive_top_pressure(_ZeroTop())
    require_positive_top_pressure(make_cam6_l32_levels())

    def guarded(x):  # the coordinate is closed over, as in the model step
        require_positive_top_pressure(_ZeroTop())
        return x

    with pytest.raises(ValueError, match="positive top interface pressure"):
        jax.jit(guarded)(jnp.asarray(1.0))
    l32 = make_cam6_l32_levels()
    assert float(jax.jit(lambda x: (require_positive_top_pressure(l32), x)[1])(
        jnp.asarray(1.0))) == 1.0

    # documented limit: a coordinate that is itself a traced argument is not inspected
    class _Traced:
        def __init__(self, sigma_half):
            self.sigma_half = sigma_half

        def pressure_at_half(self, p_s):
            return jnp.asarray(p_s)[..., None] * self.sigma_half

    def unchecked(sigma_half):
        require_positive_top_pressure(_Traced(sigma_half))
        return sigma_half

    jax.jit(unchecked)(jnp.linspace(0.0, 1.0, 6))
    with pytest.raises(ValueError, match="positive top interface pressure"):
        unchecked(jnp.linspace(0.0, 1.0, 6))
    # the log of that top is what the refusal prevents
    T, q, _, ph = _columns()
    bad = cam_fv_heights(T, ph.at[:, 0].set(0.0), q)[1]
    assert not bool(jnp.all(jnp.isfinite(bad)))
    bare = PhysicsConfig(radiation=RadiationConfig(scheme="none"),
                         convection=ConvectionConfig(scheme="none"),
                         turbulence=TurbulenceConfig(scheme="none"),
                         microphysics=MicrophysicsConfig(scheme="none"),
                         height_form="cam_fv")
    fn = make_physics(bare, model_type="mpas", dt=1800.0, surface_bulk_coeffs=None)
    with pytest.raises(ValueError, match="positive top interface pressure"):
        fn(None, None, _ZeroTop())


def test_combined_physics_refuses_unknown_form_other_lanes_and_unaudited_schemes():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    bare = PhysicsConfig(radiation=RadiationConfig(scheme="none"),
                         convection=ConvectionConfig(scheme="none"),
                         turbulence=TurbulenceConfig(scheme="none"),
                         microphysics=MicrophysicsConfig(scheme="none"))
    assert bare.height_form == "pressure_thickness"
    with pytest.raises(ValueError, match="height form must be one of"):
        make_physics(bare._replace(height_form="fv"), model_type="mpas", dt=1800.0)
    with pytest.raises(ValueError, match="wired on the MPAS lane only"):
        make_physics(bare._replace(height_form="cam_fv"), model_type="hydrostatic", dt=1800.0)
    for swap in (dict(turbulence=TurbulenceConfig(scheme="louis")),
                 dict(convection=ConvectionConfig(scheme="kuo")),
                 dict(gravity_wave_drag=GravityWaveDragConfig(scheme="lindzen"))):
        with pytest.raises(ValueError, match="audited for convection='zhang_mcfarlane'"):
            make_physics(bare._replace(height_form="cam_fv", **swap),
                         model_type="mpas", dt=1800.0)
    assert callable(make_physics(bare._replace(height_form="cam_fv"), model_type="mpas",
                                 dt=1800.0, surface_bulk_coeffs=None))


def test_five_refuses_cam_fv_heights():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.five import FiveConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    cfg = PhysicsConfig(convection=ConvectionConfig(scheme="zhang_mcfarlane"),
                        turbulence=TurbulenceConfig(scheme="clubb"))
    with pytest.raises(ValueError, match="FIVE is not audited for height_form='cam_fv'"):
        make_physics(cfg._replace(height_form="cam_fv"), model_type="mpas", dt=600.0,
                     cld_macmic_num_steps=2, five=FiveConfig(enabled=True))


def _cli(argv):
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    p = build_arg_parser()
    return build_config_from_args(_postprocess_args(p.parse_args(argv), p))


def test_cli_round_trip_default_and_validation():
    base = ["--dataset", "analytical"]
    assert _cli(base).physics_height_form == "pressure_thickness"
    cfg = _cli(base + ["--physics-height-form", "cam_fv"])
    assert cfg.physics_height_form == "cam_fv"
    # off the MPAS / cam_l32 / ZM / CLUBB configuration: all three refusals
    with pytest.raises(ValueError) as e:
        cfg.validate_strict()
    msg = str(e.value)
    assert "requires native hydrostatic MPAS physics" in msg
    assert "audited on vertical_coord='cam_l32' only" in msg
    assert "audited for convection='zhang_mcfarlane', turbulence='clubb' and gravity_wave_drag=" in msg
    with pytest.raises(ValueError, match="physics_height_form must be one of"):
        cfg._replace(physics_height_form="fv").validate_strict()
    with pytest.raises(SystemExit):
        _cli(base + ["--physics-height-form", "fv"])


def test_cam_fv_on_the_production_deck_adds_no_validation_error():
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)

    paths = ["--ic-path", "/dummy/era5.zarr", "--forcing-path", "/dummy/sst.nc",
             "--sic-path", "/dummy/sic.nc", "--solar-file", "/dummy/solar.nc",
             "--ozone-file", "/dummy/o3.nc", "--ghg-file", "/dummy/ghg.nc",
             "--aerosol-file", "/dummy/aero.nc", "--volcanic-aerosol-file", "/dummy/volc.nc",
             "--topography", "/dummy/etopo.nc", "--days", "10", "--output", "/dummy/out"]

    def resolve(extra=()):
        p = build_arg_parser()
        rows = load_yaml_config(str(_ROOT / "config" / "amip" / "amip_production.yaml"), p)
        p.set_defaults(**rows)
        return rows, build_config_from_args(_postprocess_args(p.parse_args(paths + list(extra)), p))

    def errors(cfg):
        try:
            cfg.validate_strict()
        except ValueError as e:
            return {ln.strip() for ln in str(e).splitlines()[1:]}
        return set()

    # main's production deck keeps the code default; the CAM-faithful decks select cam_fv
    rows, off = resolve()
    assert "physics_height_form" not in rows and off.physics_height_form == "pressure_thickness"
    _, cfg = resolve(["--physics-height-form", "cam_fv"])
    assert cfg.physics_height_form == "cam_fv"
    # the bare deck lacks machine paths; the switch must add nothing to those errors
    assert errors(cfg) == errors(off)
    assert not any("physics_height_form" in m for m in errors(cfg))


def test_ridge_drag_is_audited_for_cam_fv_and_reads_rho_only_for_its_dissipation():
    """cam6_ridge takes CAM's zm/zi (the cam_fv form) and builds its own
    densities (gw_prof); the host's rho reaches only the dissipation
    diagnostic, so the layer-mass density the cam_fv host passes changes no
    tendency."""
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.cam6_ridge import cam6_ridge_gwd
    from legoesm.atmosphere.physics.gravity_wave_drag.config import (
        CAM6RidgeConfig, GravityWaveDragConfig)
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import make_gwd_physics
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    rdg = GravityWaveDragConfig(scheme="cam6_ridge")
    assert callable(make_gwd_physics(rdg, "mpas", 1800.0, height_form="cam_fv"))
    bare = PhysicsConfig(radiation=RadiationConfig(scheme="none"),
                         convection=ConvectionConfig(scheme="none"),
                         turbulence=TurbulenceConfig(scheme="none"),
                         microphysics=MicrophysicsConfig(scheme="none"),
                         gravity_wave_drag=rdg, height_form="cam_fv")
    assert callable(make_physics(bare, model_type="mpas", dt=1800.0, surface_bulk_coeffs=None))

    T, q, pf, ph = _columns()
    z_full, z_half = cam_fv_heights(T, ph, q)
    ncol, nlev = T.shape
    k = jnp.arange(nlev)[None, :]
    u = 4.0 + 12.0 * jnp.cos(0.3 * k) + jnp.linspace(0.0, 6.0, ncol)[:, None]
    v = 3.0 * jnp.sin(0.2 * k) + 0.0 * u
    ridges = jnp.stack([jnp.full((ncol, 10), 800.0), jnp.full((ncol, 10), 35.0),
                        jnp.full((ncol, 10), 0.6), jnp.full((ncol, 10), 12.0),
                        jnp.full((ncol, 10), 0.05)], axis=-1)
    rho_mass, rho_eos = layer_mass_density(ph, z_half), compute_rho(T, pf, q_v=q)
    lat = jnp.zeros(ncol)
    a = cam6_ridge_gwd(u, v, T, pf, ph, z_full, z_half, rho_mass, lat, 1800.0,
                       CAM6RidgeConfig(), ridges=ridges)
    b = cam6_ridge_gwd(u, v, T, pf, ph, z_full, z_half, rho_eos, lat, 1800.0,
                       CAM6RidgeConfig(), ridges=ridges)
    assert float(jnp.max(jnp.abs(a.du_dt))) > 0.0
    for f in ("du_dt", "dv_dt", "dT_dt"):
        np.testing.assert_array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)))
    assert float(jnp.max(jnp.abs(a.eps_gwd - b.eps_gwd))) > 0.0   # the one consumer of rho
    # the heights do matter: the default form moves the drag
    zf0, zh0 = compute_heights_from_sigma(T, ph, q)
    c = cam6_ridge_gwd(u, v, T, pf, ph, zf0, zh0, rho_eos, lat, 1800.0,
                       CAM6RidgeConfig(), ridges=ridges)
    assert float(jnp.max(jnp.abs(c.du_dt - a.du_dt))) > 0.0
