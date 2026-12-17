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

from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
from legoesm.atmosphere.physics._ifs_thermo import foealfcu, lego_thermo
from legoesm.atmosphere.physics.convection import _icon_faithful as seam
from legoesm.atmosphere.physics.convection._icon_cumastrn import (
    icon_cumastrn,
    icon_kcon_levels,
    icon_sucumf,
)
from legoesm.atmosphere.physics.convection._ifs_faithful import hydrostatic_geopotential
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
                (r["ptenrhol"][:, 1:] + r["ptenrhoi"][:, 1:]) * (dz / dp),
                (TH.RG / dp) * jnp.diff(r["pmflxr"][:, 1:] + r["pmflxs"][:, 1:], axis=1),
                r["pmflxs"][:, -1], r["pcape"], r["ldcum"], r["ptenu"][:, 1:],
                r["ptenv"][:, 1:], r["pmfu"][:, 1:], r["pmflxr"][:, -1] + r["pmflxs"][:, -1],
            )

        expected = jax.jit(reference)(jax.tree.map(lambda a: a[cols], direct), dphi[cols], dp[cols])
        actual = (y.dT_dt, y.dq_v_dt, y.dq_c_conv_dt, y.dq_r_conv_dt, y.precip_frozen_sfc,
                  y.cape, y.convective_mask, y.du_dt_conv, y.dv_dt_conv, mu)
        for a, b in zip(actual, expected[:-1]):
            _bitwise(a[cols], b)
        np.testing.assert_allclose(
            np.sum(np.asarray(y.dq_r_conv_dt[cols] * dp[cols]) / TH.RG, axis=1),
            expected[-1], rtol=1e-10, atol=1e-10 * DRY_FLOOR,
        )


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
        cloud = jnp.sum(mass * o.dq_c_conv_dt, axis=1)
        precip = jnp.sum(mass * o.dq_r_conv_dt, axis=1)
        water = jnp.abs(dry + cloud + precip) / jnp.maximum(jnp.abs(precip), DRY_FLOOR)
        assert np.max(water) <= 1e-10, (name, step, np.asarray(water))
        heat = jnp.sum(mass * TH.RCPD * o.dT_dt, axis=1)
        ice_fraction = 1 - foealfcu(TH, x["pten"], IfsSmooth(False))
        ice = jnp.sum(mass * ice_fraction * o.dq_c_conv_dt, axis=1)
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


def test_pin_default_script_writes_both_outputs_and_carries(current_pin):
    with np.load(current_pin) as f:
        for arm in ("default", "openifs"):
            for suffix in ("[0].dT_dt", "[0].dq_v_dt", "[1]", "[2]", "_tree"):
                assert arm + suffix in f.files
        assert np.any(f["default[0].dT_dt"] != f["openifs[0].dT_dt"])


def test_default_bechtold_bitwise_pin(request):
    if not PIN_DATA.is_file():
        pytest.skip("bechtold_default_pin.npz is pending generation from merge-base 00adb26c3f")
    with np.load(request.getfixturevalue("current_pin")) as actual, np.load(PIN_DATA) as expected:
        assert set(actual.files) == set(expected.files)
        for key in actual.files:
            _bitwise(actual[key], expected[key])
