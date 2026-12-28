"""ICON CUMASTRN setup, public seam, and time-stepping tests."""
from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics._ifs_thermo import lego_thermo
from legoesm.atmosphere.physics._shared import hydrostatic_geopotential
from legoesm.atmosphere.physics.convection import _icon_faithful as seam
from legoesm.atmosphere.physics.convection._icon_cumastrn import (
    icon_cumastrn,
    icon_kcon_levels,
    icon_sucumf,
)
from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from legoesm.atmosphere.physics.convection.output import ConvectionOutput
from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import _resolve_convection

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / ".physics-validator/icon_oracle/tiedtke_bechtold"
SETUP = ORACLE / "setup"
PIN = ROOT / "scripts/validate/oracle/icon_tb/pin_default_bechtold.py"
PIN_DATA = Path(__file__).with_name("data") / "bechtold_default_pin.npz"
DX = 13000.0
DT = 600.0
DRY_FLOOR = 1.0e-9  # Existing host water-budget roundoff floor, test_bechtold_ifs_oracle.py.
TH = lego_thermo()
ICON = BechtoldConfig(use_ifs_ascent=True, ifs_variant="icon", dx_m=DX)


def _bitwise(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes(), (actual, expected)


@pytest.mark.parametrize(("config", "error"), [
    (ICON._replace(ifs_variant="typographical-error"), "Unknown Bechtold ifs_variant"),
    (ICON._replace(use_ifs_ascent=False), "requires use_ifs_ascent"),
    (ICON._replace(epsilon_deep=2.0e-3), "epsilon_deep"),
    (ICON._replace(dx_m=0), "dx_m > 0"),
])
def test_public_scheme_rejects_invalid_config(config, error):
    with pytest.raises(ValueError, match=error):
        bechtold_convection(*([None] * 9), DT, config, shf_w_m2=0.0, lhf_w_m2=0.0)


def test_driver_config_resolves_icon():
    cfg = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=True,
                           bechtold_ifs_variant="icon")
    assert _resolve_convection(cfg)[1].ifs_variant == "icon"
    with pytest.raises(ValueError, match="Unknown bechtold_ifs_variant"):
        ExperimentConfig(bechtold_ifs_variant="typographical-error").validate_strict()
    with pytest.raises(ValueError, match="ifs_cloudsc.*openifs"):
        ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=True,
                         bechtold_ifs_variant="icon", microphysics="ifs_cloudsc").validate_strict()


def test_setup_oracle_rebanks(tmp_path):
    compiler = shutil.which("gfortran")
    if compiler is None:
        pytest.skip("gfortran is required to rebuild the ICON setup oracle")
    result = tmp_path / "fresh.npz"
    subprocess.run([sys.executable, str(SETUP / "bank_setup.py"),
                    "--compiler", compiler, "--output", str(result)], check=True)
    with np.load(result) as actual, np.load(SETUP / "setup_oracle.npz") as expected:
        assert set(actual.files) == set(expected.files)
        for key in actual.files:
            _bitwise(actual[key], expected[key])


@pytest.mark.parametrize("name", ["synthetic", "L32", "L137", "STRESS"])
def test_setup_levels_bitwise(name):
    with np.load(SETUP / "setup_oracle.npz") as bank:
        p, phi, rg = (jnp.asarray(bank[f"{name}_{key}"]) for key in ("p", "phi", "rg"))
        k1, k2 = jax.jit(icon_kcon_levels)(p)
        k700 = jax.jit(seam.icon_k700)(p)
        k950 = jax.jit(seam.icon_k950)(phi, rg)
        _bitwise(jnp.stack((k1, k2, k700, k950), axis=-1), bank[f"{name}_levels"])


def test_setup_masks_bitwise():
    with np.load(SETUP / "setup_oracle.npz") as bank:
        _bitwise(seam.icon_tropics_mask(bank["latitude"]), bank["tropics_mask"])
        raw = [seam.icon_mountain_mask(*args)
               for args in zip(bank["own"], bank["neighbours"], bank["resolution"])]
        smoothed = [seam.icon_mountain_cell_avg(*args)
                    for args in zip(bank["centres"], bank["edges"])]
        _bitwise(raw, bank["mtnmask"])
        _bitwise(smoothed, bank["cell_avg"])


def test_setup_oracle_catches_wrong_height(monkeypatch):
    with np.load(SETUP / "setup_oracle.npz") as bank:
        expected = bank["synthetic_levels"][:, 3]
        phi, rg = jnp.asarray(bank["synthetic_phi"]), bank["synthetic_rg"]
        _bitwise(seam.icon_k950(phi, rg), expected)
        monkeypatch.setattr(seam, "_H950_STANDARD", 600.0)
        with pytest.raises(AssertionError):
            _bitwise(seam.icon_k950(phi, rg), expected)


def _fixture(name):
    with np.load(ORACLE / f"banked/fixtures/L13_{name}.npz") as f:
        return {k[3:]: jnp.asarray(f[k]) for k in f.files
                if k.startswith("in_") and k not in ("in_pmean", "in_ktdia")}


def _latitude(x):
    # The bank specifies a mask, so choose representative latitudes with that
    # exact mask. The separate setup bank exercises the taper.
    return jnp.where(x["trop_mask"] == 1.0, 0.0, 45.0)


def _run_seam(x, config):
    return seam.icon_faithful_convection(
        x["pten"], x["pqen"], x["pap"], x["paph"], x["puen"], x["pven"], DT, config,
        -x["pahfs"][:, -1], -x["pqhfl"][:, -1] * TH.RLVTT, x["ildland"],
        x["ptenta"], x["ptenqa"], x["ptent"], x["ptenq"], x["pvervel"], ConvectionOutput,
        latitude_deg=_latitude(x), mtnmask=x["mtnmask"], q_c=x["plen"], q_i=x["pien"],
    )


def _direct_inputs(x):
    """Start with Fortran fixture inputs and replace the quantities derived at the seam."""
    x = dict(x)
    phi, phih = hydrostatic_geopotential(x["pten"], x["pqen"], x["paph"])
    x.update(pgeo=phi, pgeoh=phih, zdgeoh=-jnp.diff(phih, axis=1),
             plitot=x["plen"] + x["pien"],
             ptenu=jnp.zeros_like(x["pten"]), ptenv=jnp.zeros_like(x["pten"]))
    # Start with the fixture's kg/m2/s flux, but match the public unit conversion.
    x["pqhfl"] = x["pqhfl"].at[:, -1].set(-(-x["pqhfl"][:, -1] * TH.RLVTT) / TH.RLVTT)
    x.update(k700=seam.icon_k700(x["pap"]), k950=seam.icon_k950(phi, TH.RG))
    for key in ("ildland", "ildlake", "ildshcv"):
        x[key[1:]] = x.pop(key) != 0
    return {k: jnp.pad(v, ((0, 0), (1, 0))) if v.ndim == 2 else v for k, v in x.items()}


@pytest.mark.parametrize("name", ["L32", "L137", "STRESS"])
def test_hard_seam_bitwise_vs_direct_cumastrn(name):
    x = _fixture(name)
    cfg = ICON._replace(ifs_hard_switches=True)
    y, mu = jax.jit(partial(_run_seam, config=cfg))(x)
    direct = jax.jit(_direct_inputs)(x)
    dphi = direct["zdgeoh"][:, 1:]
    dp = direct["zdph"][:, 1:]
    K = x["pten"].shape[1]
    kcon1, kcon2 = icon_kcon_levels(x["pap"])
    # Run columns with the static SUCUMF bounds, grouping equal bounds to
    # independently exercise the new traced loop masks in the public seam.
    levels = np.stack((kcon1, kcon2), axis=1)
    for k1, k2 in np.unique(levels, axis=0):
        cols = np.all(levels == (k1, k2), axis=1)
        p = dict(icon_sucumf(DX, None, TH.RG), kcon1=int(k1), kcon2=int(k2))

        def reference(a, dz, dp):
            r = jax.vmap(lambda col: icon_cumastrn(TH, K, 1, DT, p, col))(a)
            return (
                r["ptent"][:, 1:] - a["ptent"][:, 1:], r["ptenq"][:, 1:] - a["ptenq"][:, 1:],
                r["ptenrhol"][:, 1:] * (dz / dp), r["ptenrhoi"][:, 1:] * (dz / dp),
                (TH.RG / dp) * jnp.diff(r["pmflxr"][:, 1:] + r["pmflxs"][:, 1:], axis=1),
                r["pmflxs"][:, -1], r["pcape"], r["ldcum"], r["ptenu"][:, 1:],
                r["ptenv"][:, 1:], r["pmfu"][:, 1:], r["pmflxr"][:, -1] + r["pmflxs"][:, -1],
            )

        expected = jax.jit(reference)(jax.tree.map(lambda a: a[cols], direct), dphi[cols], dp[cols])
        actual = (y.dT_dt, y.dq_v_dt, y.dq_c_conv_dt, y.dq_i_conv_dt, y.dq_r_conv_dt, y.precip_frozen_sfc,
                  y.cape, y.convective_mask, y.du_dt_conv, y.dv_dt_conv, mu)
        for a, b in zip(actual, expected[:-1]):
            _bitwise(a[cols], b)
        np.testing.assert_allclose(
            np.sum(np.asarray(y.dq_r_conv_dt[cols] * dp[cols]) / TH.RG, axis=1),
            expected[-1], rtol=1e-10, atol=1e-10 * DRY_FLOOR,
        )


def test_hard_seam_routes_ice_and_liquid_bitwise():
    x = _fixture("L32")
    cfg = ICON._replace(ifs_hard_switches=True)
    y, _ = jax.jit(partial(_run_seam, config=cfg))(x)
    params = icon_sucumf(DX, None, TH.RG)
    kcon1, kcon2 = icon_kcon_levels(x["pap"])
    nlev = x["pten"].shape[1]

    def reference(a, k1, k2):
        r = icon_cumastrn(
            TH, nlev, 1, DT, dict(params, kcon1=k1, kcon2=k2), a, hard_switches=True,
        )
        volume_per_mass = a["zdgeoh"][1:] / a["zdph"][1:]
        return r["ptenrhol"][1:] * volume_per_mass, r["ptenrhoi"][1:] * volume_per_mass

    liquid, ice = jax.jit(jax.vmap(reference))(jax.jit(_direct_inputs)(x), kcon1, kcon2)
    assert np.any(np.asarray(ice) != 0.0), "fixture must exercise ice detrainment"
    _bitwise(y.dq_c_conv_dt, liquid)
    _bitwise(y.dq_i_conv_dt, ice)
    assert np.any(np.asarray(y.dq_i_conv_dt) != 0.0)


def test_seam_lightning_fields_preserve_all_other_outputs():
    x = _fixture("L32")
    off, mu_off = jax.jit(partial(_run_seam, config=ICON))(x)
    enabled = ICON._replace(icon_lpi=True, icon_lfd=True)
    on, mu_on = jax.jit(partial(_run_seam, config=enabled))(x)
    names = {"lpi", "mlpi", "koi", "lfd"}
    for key in off._fields:
        before, after = getattr(off, key), getattr(on, key)
        if key in names:
            assert before is None
            assert after.shape == (x["pten"].shape[0],)
            assert np.all(np.isfinite(after))
        elif before is None:
            assert after is None
        else:
            _bitwise(before, after)
    assert np.any(on.lpi > 0) and np.any(on.lfd > 0)
    _bitwise(mu_off, mu_on)


def test_smooth_seam_temperature_gradient():
    x = jax.tree.map(lambda a: a[:1], _fixture("L32"))

    def loss(t):
        o, _ = _run_seam(dict(x, pten=t), ICON)
        return jnp.sum(o.dT_dt ** 2), o.convective_mask

    (_, convects), gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))(x["pten"])
    assert convects[0]
    assert np.all(np.isfinite(gradient))
    assert np.any(gradient != 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["L32", "L137", "STRESS"])
def test_icon_public_single_column_48_steps(name):
    x = _fixture(name)

    def column(col):
        a = jax.tree.map(lambda v: v[None], col)
        o, mu, noise = bechtold_convection(
            a["pten"], a["pqen"], a["pap"], a["paph"], a["puen"], a["pven"],
            jnp.zeros_like(a["pten"]), jnp.zeros(1, a["pten"].dtype), None, DT, ICON,
            shf_w_m2=-a["pahfs"][:, -1], lhf_w_m2=-a["pqhfl"][:, -1] * TH.RLVTT,
            land_frac=a["ildland"], dT_dt_dyn=a["ptenta"], dq_dt_dyn=a["ptenqa"],
            dT_dt_rad=a["ptent"] - a["ptenta"], omega=a["pvervel"], latitude_deg=_latitude(a),
            mtnmask=a["mtnmask"], q_c=a["plen"], q_i=a["pien"],
        )
        return jax.tree.map(lambda v: v[0], (o, mu, noise))

    advance = jax.jit(lambda columns: jax.lax.map(column, columns))
    mass = x["zdph"] / TH.RG
    bank = json.loads((ORACLE / "banked/smooth_gaps.json").read_text())
    case = f"L13 {name}"
    step1_band = bank["enthalpy_hard"][case] + bank["enthalpy_smooth_minus_hard"][case]
    for step in range(1, 49):
        o, mu, noise = advance(x)
        assert all(np.all(np.isfinite(a)) for a in jax.tree.leaves((o, mu, noise)))
        dry = jnp.sum(mass * o.dq_v_dt, axis=1)
        liquid = jnp.sum(mass * o.dq_c_conv_dt, axis=1)
        ice = jnp.sum(mass * o.dq_i_conv_dt, axis=1)
        precip = jnp.sum(mass * o.dq_r_conv_dt, axis=1)
        water = jnp.abs(dry + liquid + ice + precip) / jnp.maximum(jnp.abs(precip), DRY_FLOOR)
        assert np.max(water) <= 1e-10, (name, step, np.asarray(water))
        heat = jnp.sum(mass * TH.RCPD * o.dT_dt, axis=1)
        residual = heat + TH.RLVTT * dry - (TH.RLSTT - TH.RLVTT) * (ice + o.precip_frozen_sfc)
        peak_residual = float(jnp.max(jnp.abs(residual)))
        peak_heat = float(jnp.max(jnp.abs(heat)))
        if peak_heat == 0.0:
            assert peak_residual == 0.0
        normalized = peak_residual / peak_heat if peak_heat else 0.0
        print(f"{case} step {step:02d}: enthalpy residual {normalized:.9e}, bank band {step1_band:.9e}")
        if step == 1:
            assert normalized <= step1_band
        x = dict(x, pten=x["pten"] + DT * o.dT_dt, pqen=x["pqen"] + DT * o.dq_v_dt,
                 puen=x["puen"] + DT * o.du_dt_conv, pven=x["pven"] + DT * o.dv_dt_conv)
        assert all(np.all(np.isfinite(x[k])) for k in ("pten", "pqen", "puen", "pven"))


@pytest.fixture(scope="module")
def current_pin(tmp_path_factory):
    output = tmp_path_factory.mktemp("bechtold-pin") / "pin.npz"
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    subprocess.run([sys.executable, str(PIN), str(ROOT), str(output)], check=True, env=env)
    return output


def test_pin_default_script_writes_all_outputs_and_carries(current_pin):
    with np.load(current_pin) as f:
        for arm in ("default", "openifs"):
            for suffix in ("[0].dT_dt", "[0].dq_v_dt", "[1]", "[2]", "_tree"):
                assert arm + suffix in f.files
        for suffix in ("[0].dT_dt", "[0].dq_v_dt", "[1]", "_tree"):
            assert "tiedtke" + suffix in f.files
        assert np.any(f["tiedtke[0].convective_mask"] > 0)
        assert np.any(f["default[0].dT_dt"] != f["openifs[0].dT_dt"])


def test_default_convection_bitwise_pin(current_pin):
    """The default Bechtold, OpenIFS and Tiedtke arms keep their stored values.

    Renewed for #3080: ``default[0].dT_dt`` and ``default[0].dq_v_dt``. The
    implicit transport now solves for the change, which moves them by at most
    1.9e-13 of their largest value. Every other array is as banked at f0ed885b76.
    """
    with np.load(current_pin) as actual, np.load(PIN_DATA) as expected:
        assert set(actual.files) == set(expected.files)
        for key in actual.files:
            reference = expected[key]
            if key.endswith("_tree"):
                # The inactive KOE plume, four lightning diagnostics and the KF-Eta
                # energy correction (16c23fdc62) are trailing None slots. Preserve
                # the pinned leaves and carries.
                fields, end, carries = reference.item().rpartition("]),")
                assert end
                reference = np.asarray(fields + ", None" * 6 + end + carries)
            _bitwise(actual[key], reference)


@pytest.fixture(scope="module")
def icon_deck():
    return _load_icon_deck("amip_icon_tb.yaml")


def _load_icon_deck(name):
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run import run_amip

    parser = run_amip.build_arg_parser()
    defaults = load_yaml_config(str(ROOT / "config/amip" / name), parser)
    parser.set_defaults(**defaults, _config_keys=frozenset(defaults))
    # Supply the path arguments the production launcher normally provides.
    # Only the shipped orography is read for this one-step smoke.
    argv = [
        "--ic-path", "era5_ic.zarr",
        "--topography", str(ROOT / "data/bathymetry/etopo_1deg.nc"),
        "--forcing-path", "sst.nc", "--solar-file", "solar.nc",
        "--ghg-file", "ghg.nc", "--ozone-file", "ozone.nc",
        "--aerosol-file", "aerosol.nc",
    ]
    args = parser.parse_args(argv)
    run_amip._resolve_land_model(args, parser, argv)
    config = run_amip.build_config_from_args(run_amip._postprocess_args(args, parser, argv))
    config.validate_strict()
    return config


def test_lightning_deck_only_enables_lightning(icon_deck):
    enabled = _load_icon_deck("amip_icon_tb_lightning.yaml")
    assert enabled.bechtold_icon_lpi is True
    assert enabled.bechtold_icon_lfd is True
    assert enabled._replace(bechtold_icon_lpi=False, bechtold_icon_lfd=False) == icon_deck


def _terrain(grid):
    from legoesm.grids.topography import TopographyConfig, load_real_topography

    return load_real_topography(grid, TopographyConfig(
        source="file", path=str(ROOT / "data/bathymetry/etopo_1deg.nc"),
        smoothing_passes=0))


@pytest.mark.parametrize("grid_type,res", [("latlon", 6), ("cubed_sphere", 3), ("mpas", 0)])
def test_mountain_mask_grid_matches_scalar(grid_type, res):
    from legoesm import constants
    from legoesm.grids.factory import create_grid
    from legoesm.grids.topography import cell_neighbour_tables

    grid = create_grid(grid_type, res)
    shape = grid.grid_shape_2d
    vertex, edge = cell_neighbour_tables(grid)
    v_degree = np.count_nonzero(vertex >= 0, axis=0)
    e_degree = np.count_nonzero(edge >= 0, axis=0)
    expected_degrees = {
        "latlon": ({5, 8}, {3, 4}),
        "cubed_sphere": ({7, 8}, {4}),
        "mpas": ({5}, {5}),
    }
    assert (set(v_degree), set(e_degree)) == expected_degrees[grid_type]

    random_phis = constants.g * np.random.default_rng(247).uniform(0, 3500, shape)
    for phis in (random_phis, _terrain(grid)[0]):
        h = np.asarray(phis, dtype=np.float64).reshape(-1) / constants.g
        raw = np.array([seam.icon_mountain_mask(own, h[nb[nb >= 0]], DX)
                        for own, nb in zip(h, vertex.T)])
        expected = [seam.icon_mountain_cell_avg(own, raw[nb[nb >= 0]])
                    for own, nb in zip(raw, edge.T)]
        mask = seam.build_icon_mountain_mask(grid, phis, DX)
        assert np.ptp(mask) > 0
        _bitwise(mask, np.asarray(expected).reshape(shape))
    _bitwise(seam.build_icon_mountain_mask(grid, np.zeros(shape), DX), np.zeros(shape))


def test_icon_column_mesh_uses_native_triangle_neighbours():
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import build_icon_column_mesh
    from legoesm.grids.factory import create_grid
    from legoesm.grids.icon_grid import build_icon_grid
    from legoesm.grids.topography import cell_neighbour_tables

    native = build_icon_grid(create_grid("mpas", 0))
    grid = build_icon_column_mesh(native, constants.Omega)
    vertex, edge = cell_neighbour_tables(grid)
    by_vertex = np.asarray(native.v2c)[np.asarray(native.c2v)]
    for i, edge_native in enumerate(np.asarray(native.c2e2c)):
        assert set(edge[:, i]) == set(edge_native)
        assert set(vertex[:, i]) - {-1} == set(by_vertex[i].flat) - {-1, i}


@pytest.fixture
def icon_fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(old)


@pytest.fixture
def icon_columns(icon_deck, icon_fp64):
    from legoesm import constants
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels

    # MPAS res0 (12 cells) is the smallest MPAS mesh. Keep CAM L32 and all
    # scheme selections from the resolved deck.
    cfg = icon_deck._replace(grid=icon_deck.grid._replace(resolution=0))
    grid = create_grid(cfg.grid.grid_type, cfg.grid.resolution)
    sigma = make_cam6_l32_levels()
    phis, land = _terrain(grid)
    grid = grid._replace(land_frac=land)
    s2 = grid.grid_shape_2d
    s3 = (*s2, sigma.n_levels)
    p_s = jnp.full(s2, constants.p_ref)
    z = jnp.linspace(1, 0, sigma.n_levels)
    T = jnp.broadcast_to(302.0 - 80.0 * z, s3)
    q_v = jnp.broadcast_to(0.019 * jnp.exp(-5.0 * z), s3)
    # Distinct nonzero values per species and per cell catch a swap or
    # erroneous broadcasting/reordering at either call site.
    q_c = jnp.broadcast_to(1e-6 * (1 + jnp.arange(s2[0])[:, None]), s3)
    q_i = jnp.broadcast_to(1e-7 * (1 + jnp.arange(s2[0])[:, None]), s3)
    zero = jnp.zeros(s3)
    state = HydrostaticState(
        u=Field(zero), v=Field(zero), T=Field(T),
        p_s=Field(p_s), phis=Field(jnp.asarray(phis)),
        tracers={name: Field(value) for name, value in
                 (("q_v", q_v), ("q_c", q_c), ("q_i", q_i), ("q_r", zero))},
    )
    return cfg, grid, sigma, state


@pytest.fixture
def icon_pipeline_columns(icon_columns):
    cfg, grid, sigma, state = icon_columns
    # The unified pipeline has no prognostic CLUBB moment, same-step cloud
    # fraction, or MG2 snow-number hand-off. These choices apply to its tests.
    cfg = cfg._replace(
        morrison_warm_rain_incloud=False, morrison_warm_rain_scheme="kk2000",
        clubb_prognostic=False, clubb_liquid_partition=False,
        clubb_c14=None, clubb_c8=None, clubb_c11=None, clubb_c11b=None,
        clubb_gamma_coefb=None, clubb_c_k10=None, clubb_c6rtb=None,
    )
    return cfg, grid, sigma, state


def _assert_icon_inputs(kwargs, grid, mask, state):
    expected_lat = jnp.degrees(grid.grid_lat).reshape(-1)
    assert np.ptp(expected_lat) > 0 and np.ptp(mask) > 0
    np.testing.assert_array_equal(kwargs["latitude_deg"], expected_lat)
    np.testing.assert_array_equal(kwargs["mtnmask"], mask.reshape(-1))
    for name in ("q_c", "q_i"):
        expected = (state.tracers[name].data if name in state.tracers
                    else jnp.zeros_like(state.T.data))
        np.testing.assert_array_equal(kwargs[name], expected)


def _spy_icon_seam(monkeypatch):
    real = seam.icon_faithful_convection
    calls = []

    def spy(*args, **kwargs):
        names = ("latitude_deg", "mtnmask", "q_c", "q_i", "shf_w_m2", "lhf_w_m2")
        # The MPAS combined step can call convection under jax.checkpoint.
        jax.debug.callback(calls.append, {name: kwargs[name] for name in names})
        return real(*args, **kwargs)

    monkeypatch.setattr(seam, "icon_faithful_convection", spy)
    return calls


def _step_pipeline(pipe, grid, cfg, state, **kwargs):
    T, p_s = state.T.data, state.p_s.data
    z2 = jnp.zeros_like(p_s)
    z3 = jnp.zeros_like(T)
    tr = {k: v.data for k, v in state.tracers.items()}
    # Synthetic optical depth supplies Morrison's configured CCN input.
    aerosol_od = jnp.full_like(T, 0.03 / T.shape[-1]).reshape(-1, T.shape[-1])
    tke = jnp.full_like(aerosol_od, pipe.turbulence_config.tke_min)
    return pipe.build_step_unified(static_need_rad=False, jit=False)(
        False, T, p_s, tr["q_v"], tr.get("q_c"), tr["q_r"], None,
        state.u.data, state.v.data, jnp.full_like(p_s, 303.0), z2,
        grid.grid_lat, grid.grid_lon, 1.0, 0.0, cfg.dycore.dt,
        None, None, None, aerosol_od, z3, z2, z2, z2, z2, z2,
        q_i=tr.get("q_i"), tke=tke,
        ice_T_skin=jnp.full_like(p_s, pipe.T_ice), **kwargs,
    )[0]


def test_icon_without_explicit_terrain_raises(icon_pipeline_columns):
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics
    from legoesm.driver.physics_pipeline import build_physics_pipeline

    cfg, grid, sigma, state = icon_pipeline_columns
    with pytest.raises(ValueError, match="requires explicit surface geopotential phis"):
        seam.build_icon_mountain_mask(grid, None, cfg.bechtold_dx_m)
    with pytest.raises(ValueError, match="requires icon_mtnmask built from explicit phis"):
        make_convection_physics(
            ConvectionConfig(scheme="bechtold", bechtold=_resolve_convection(cfg)[1]),
            "mpas", DT,
        )
    pipe = build_physics_pipeline(grid, sigma, cfg)
    heat = jnp.full_like(state.p_s.data, 120.0)
    with pytest.raises(ValueError, match="requires an explicit mountain mask"):
        _step_pipeline(pipe, grid, cfg, state,
                       sfc_shflx_override=heat, sfc_lhflx_override=heat)


def test_icon_deck_one_pipeline_step(icon_pipeline_columns, monkeypatch):
    from legoesm.driver.physics_pipeline import build_physics_pipeline

    cfg, grid, sigma, state = icon_pipeline_columns
    pipe = build_physics_pipeline(grid, sigma, cfg, phis=state.phis.data)
    pipe.f_land = grid.land_frac
    calls = _spy_icon_seam(monkeypatch)
    heat = jnp.full_like(state.p_s.data, 120.0)
    out = _step_pipeline(pipe, grid, cfg, state,
                         sfc_shflx_override=heat, sfc_lhflx_override=heat)
    assert all(np.all(np.isfinite(a)) for a in jax.tree.leaves(out))
    jax.effects_barrier()
    [inputs] = calls
    _assert_icon_inputs(inputs, grid, pipe.icon_mtnmask, state)
    np.testing.assert_array_equal(inputs["shf_w_m2"], heat)
    np.testing.assert_array_equal(inputs["lhf_w_m2"], heat)


def test_icon_deck_one_mpas_combined_step(icon_columns, monkeypatch):
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from legoesm.core.field import Field
    from legoesm.driver.model_driver import _standalone_cloud_config
    from legoesm.driver.physics_pipeline import (
        _resolve_microphysics,
        convection_config_for,
        gwd_config_for,
        moisture_registry_for,
        rrtmgp_config_from_experiment,
        turbulence_config_for,
    )

    cfg, grid, sigma, state = icon_columns
    _, morrison = _resolve_microphysics(cfg)
    config = PhysicsConfig(
        convection=convection_config_for(cfg),
        turbulence=turbulence_config_for(cfg),
        microphysics=MicrophysicsConfig(scheme=cfg.microphysics, morrison=morrison),
        gravity_wave_drag=gwd_config_for(cfg),
        radiation=RadiationConfig(
            scheme="rrtmgp", cloud_scheme=cfg.cloud_scheme,
            rrtmgp=rrtmgp_config_from_experiment(
                cfg, include_clouds=True, compute_fp32=True),
            cloud_config=_standalone_cloud_config(
                cfg, cfg.cloud_scheme, allow_convective_cloud=True),
            use_clubb_cloud_fraction=cfg.use_clubb_cloud_fraction,
        ),
    )
    mask = seam.build_icon_mountain_mask(grid, state.phis.data, cfg.bechtold_dx_m)
    dt = cfg.dycore.dt * cfg.physics_update_steps
    # Exercise the MPAS driver's held-radiation physics step with synthetic
    # boundary forcing. Keep the deck's CLUBB/MG2 subcycle and tracer registry.
    step = make_physics(config, model_type="mpas", dt=dt, need_rad=False,
                        cld_macmic_num_steps=cfg.cld_macmic_num_steps,
                        f_land=grid.land_frac, land_beta=cfg.land_beta,
                        icon_mtnmask=mask)
    zero = jnp.zeros_like(state.T.data)
    tracers = {name: state.tracers.get(name, Field(zero))
               for name in moisture_registry_for(cfg.microphysics, morrison).names}
    state = state._replace(
        tracers=tracers, u=Field(jnp.zeros((grid.nEdges, sigma.n_levels))), v=None)
    phys_state = init_physics_state(grid.nCells, sigma.n_levels, config, dtype=zero.dtype)
    heat = jnp.full_like(state.p_s.data, 120.0)
    forcing = dict(shflx_sfc=heat, lhflx_sfc=heat, T_sfc=jnp.full_like(heat, 303.0),
                   beta_land=jnp.full_like(heat, cfg.land_beta),
                   aerosol_od=jnp.full_like(zero, 0.03 / sigma.n_levels),
                   aerosol_ccn_aod=jnp.full_like(heat, 0.03))
    calls = _spy_icon_seam(monkeypatch)
    tend, aux = step(state, grid, sigma, phys_state=phys_state, forcing=forcing)
    assert all(np.all(np.isfinite(a)) for a in jax.tree.leaves((tend, aux)))
    jax.effects_barrier()
    [inputs] = calls
    _assert_icon_inputs(inputs, grid, mask, state)
    np.testing.assert_array_equal(inputs["shf_w_m2"], heat)
    np.testing.assert_array_equal(inputs["lhf_w_m2"], heat)


def test_icon_one_hydrostatic_bridge_step(icon_columns, monkeypatch):
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics

    cfg, grid, sigma, state = icon_columns
    mask = seam.build_icon_mountain_mask(grid, state.phis.data, cfg.bechtold_dx_m)
    bridge = make_convection_physics(
        ConvectionConfig(scheme="bechtold", bechtold=_resolve_convection(cfg)[1]),
        "mpas", DT, icon_mtnmask=mask,
    )
    calls = _spy_icon_seam(monkeypatch)
    heat = jnp.full_like(state.p_s.data, 120.0)
    tend, aux = bridge(state, grid, sigma, forcing={"shflx_sfc": heat, "lhflx_sfc": heat})
    assert all(np.all(np.isfinite(a)) for a in jax.tree.leaves((tend, aux)))
    jax.effects_barrier()
    [inputs] = calls
    _assert_icon_inputs(inputs, grid, mask, state)
    np.testing.assert_array_equal(inputs["shf_w_m2"], heat)
    np.testing.assert_array_equal(inputs["lhf_w_m2"], heat)


def test_hydrostatic_bridge_books_signed_icon_rain_at_the_surface(icon_columns, monkeypatch):
    from legoesm import constants
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics

    cfg, grid, sigma, state = icon_columns
    mass = sigma.layer_thickness_dp(state.p_s.data) / constants.g
    z = jnp.zeros_like(state.T.data)
    # An upper layer produces rain and a lower layer evaporates some of it.
    # Positive-only integration would overcount the surface flux.
    rain = z.at[:, -2].set(2e-4).at[:, -1].set(-1e-4)
    cloud = z.at[:, -2].set(3e-5)
    qv = -(rain + cloud)

    def signed_rain(*args, **kwargs):
        return ConvectionOutput(
            dT_dt=z, dq_v_dt=qv / mass, dq_c_conv_dt=cloud / mass,
            dq_r_conv_dt=rain / mass, cape=z[:, 0], convective_mask=z[:, 0] == 0,
        ), z

    monkeypatch.setattr(seam, "icon_faithful_convection", signed_rain)
    bridge = make_convection_physics(
        ConvectionConfig(scheme="bechtold", bechtold=_resolve_convection(cfg)[1]), "mpas", DT,
        icon_mtnmask=seam.build_icon_mountain_mask(grid, state.phis.data, cfg.bechtold_dx_m))
    heat = jnp.full_like(state.p_s.data, 120.0)
    tend, _ = bridge(state, grid, sigma, forcing={"shflx_sfc": heat, "lhflx_sfc": heat})
    assert "q_r" not in tend.tracer_tendencies
    surface_rain = tend.precip_conv_sfc.data
    assert np.all(surface_rain > 0)
    dq = tend.tracer_tendencies
    residual = jnp.sum(mass * (dq["q_v"].data + dq["q_c"].data), axis=-1) + surface_rain
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-14)


_ICON_INPUTS = {"latitude_deg", "mtnmask", "q_c", "q_i"}
_BASE_INPUTS = {
    "T", "q_v", "p_full", "p_half", "u", "v", "dt", "config",
    "conv_prog_profile", "conv_stoch_state", "prng_key", "moisture_convergence",
    "land_frac", "shf_w_m2", "lhf_w_m2",
}


def _record_bechtold(calls):
    def record(**kwargs):
        calls.append(kwargs)
        T = kwargs["T"]
        zero = jnp.zeros_like(T)
        zcol = jnp.zeros(T.shape[0], dtype=T.dtype)
        return (ConvectionOutput(dT_dt=zero, dq_v_dt=zero, dq_c_conv_dt=zero,
                                 cape=zcol, convective_mask=zcol.astype(bool)),
                kwargs["conv_prog_profile"], kwargs["conv_stoch_state"])

    return record


def test_pipeline_books_icon_convective_momentum(icon_pipeline_columns):
    from legoesm import constants
    from legoesm.driver.physics_pipeline import build_physics_pipeline

    cfg, grid, sigma, state = icon_pipeline_columns
    pipe = build_physics_pipeline(grid, sigma, cfg, phis=state.phis.data)
    # Prescribed heat supplies the trigger. Isolate the convective wind
    # increment from drag and turbulent momentum transfer.
    pipe.turbulence_fn = pipe.gwd_fn = None
    mass = sigma.layer_thickness_dp(state.p_s.data) / constants.g
    flux = jnp.zeros_like(state.T.data).at[:, -2].set(0.05).at[:, -1].set(-0.05)
    du = flux / mass
    calls = []
    record = _record_bechtold(calls)

    def transfer_momentum(**kwargs):
        out, prog, stoch = record(**kwargs)
        return out._replace(du_dt_conv=du, dv_dt_conv=-du), prog, stoch

    pipe.convection_fn = transfer_momentum
    heat = jnp.full_like(state.p_s.data, 120.0)
    out = _step_pipeline(pipe, grid, cfg, state,
                         sfc_shflx_override=heat, sfc_lhflx_override=heat)
    assert len(calls) == 1
    _bitwise(out.du_dt, du)
    np.testing.assert_array_equal(out.dv_dt, -du)
    for tendency in (out.du_dt, out.dv_dt):
        np.testing.assert_allclose(jnp.sum(mass * tendency, axis=-1), 0.0,
                                   rtol=0, atol=1e-16)


@pytest.mark.parametrize(("variant", "flux_source"), [
    ("icon", "bulk"), ("icon", "tiled"), ("icon", "prescribed"),
    ("openifs", "bulk"), ("openifs", "tiled"), ("openifs", "prescribed"),
])
def test_pipeline_bechtold_call_kwargs(icon_pipeline_columns, variant, flux_source):
    from legoesm.driver.physics_pipeline import build_physics_pipeline

    cfg, grid, sigma, state = icon_pipeline_columns
    cfg = cfg._replace(bechtold_ifs_variant=variant)
    pipe = build_physics_pipeline(grid, sigma, cfg, phis=state.phis.data)
    pipe.f_land = grid.land_frac
    calls = []
    pipe.convection_fn = _record_bechtold(calls)
    heat = jnp.full_like(state.p_s.data, 120.0)
    kwargs = {}
    if flux_source == "tiled":
        pipe.surface_tiled = True
        pipe.f_land = jnp.linspace(0, 1, grid.nCells)
        kwargs["T_land"] = jnp.full_like(heat, 305.0)
    elif flux_source == "prescribed":
        kwargs.update(sfc_shflx_override=heat, sfc_lhflx_override=heat)
    _step_pipeline(pipe, grid, cfg, state, **kwargs)
    [passed] = calls
    assert set(passed) == _BASE_INPUTS | {"dT_dt_rad"} | (
        _ICON_INPUTS if variant == "icon" else set())
    if variant == "icon":
        _assert_icon_inputs(passed, grid, pipe.icon_mtnmask, state)
    if flux_source == "prescribed":
        np.testing.assert_array_equal(passed["shf_w_m2"], heat)
        np.testing.assert_array_equal(passed["lhf_w_m2"], heat)
    elif flux_source == "tiled":
        np.testing.assert_array_equal(passed["land_frac"], pipe.f_land)
        assert np.ptp(passed["shf_w_m2"]) > 0
    else:
        assert np.any(passed["lhf_w_m2"] != 0)


@pytest.mark.parametrize("variant", ["icon", "openifs"])
def test_hydrostatic_bechtold_call_kwargs(icon_columns, monkeypatch, variant):
    from legoesm.atmosphere.physics.convection import integration
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig

    cfg, grid, sigma, state = icon_columns
    cfg = cfg._replace(bechtold_ifs_variant=variant)
    # The bridge supplies zeroes for both absent condensate species.
    state = state._replace(tracers={"q_v": state.tracers["q_v"]})
    calls = []
    monkeypatch.setattr(integration, "bechtold_convection", _record_bechtold(calls))
    mask = seam.build_icon_mountain_mask(grid, state.phis.data, cfg.bechtold_dx_m)
    bridge = integration.make_convection_physics(
        ConvectionConfig(scheme="bechtold", bechtold=_resolve_convection(cfg)[1]),
        "hydrostatic", DT, icon_mtnmask=mask,
    )
    heat = jnp.full_like(state.p_s.data, 120.0)
    bridge(state, grid, sigma, forcing={"shflx_sfc": heat, "lhflx_sfc": heat})
    [passed] = calls
    assert set(passed) == _BASE_INPUTS | {
        "dT_dt_dyn", "dq_dt_dyn", "col_index", "icon_koe", "koe_config",
    } | (
        _ICON_INPUTS if variant == "icon" else set())
    assert passed["icon_koe"] is False
    assert passed["koe_config"] is None
    if variant == "icon":
        _assert_icon_inputs(passed, grid, mask, state)
