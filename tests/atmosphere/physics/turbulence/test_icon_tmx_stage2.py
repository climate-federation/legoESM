"""Direct column contracts, source transcription, and compiled ICON stage-2 checks."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx

from legoesm import constants

ROOT = Path(__file__).resolve().parents[4]
ORACLE = ROOT / ".physics-validator" / "icon_oracle" / "aes_tmx"
ICON = Path(
    os.environ.get(
        "ICON_TMX_SOURCE", "/burg/glab/users/pg2328/icon-model-2026.10/src/atm_phy_aes/tmx"
    )
)
DEV_FIX = os.environ.get("ICON_TMX_STAGE2_FIXTURES")
FIX = Path(DEV_FIX) if DEV_FIX else ORACLE / "banked" / "stage2"


def _jit_parity(fn, *args):
    eager = fn(*args)
    compiled = jax.jit(fn)(*args)
    assert jax.tree.structure(eager) == jax.tree.structure(compiled)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
    return eager


def _grads(fn, *args):
    check_grads(fn, args, order=2, modes=("fwd", "rev"), eps=1e-6)


def _row(*values):
    return jnp.array([values], dtype=jnp.float64)


def test_vertical_wind_boundaries_momentum_budget_grads_and_jit():
    rho = _row(np.nan, 1.0, 1.2, 1.4, np.nan)
    ih = _row(np.nan, 0.4, 0.5, 0.6, np.nan)
    iz = _row(0.9, 0.8, 0.7, 0.6)
    km = _row(0.7, 0.8, 1.0, 1.1)
    div = _row(0.01, -0.02, 0.03, 0.04)
    state = _row(np.nan, 0.2, -0.3, 0.4, np.nan)
    horiz = _row(np.nan, 0.003, -0.004, 0.002, np.nan)
    dt = 0.25

    def solve(w, k, d, h, r):
        return tmx.vdiff_vert_wind(
            dt,
            rho.at[:, 1:-1].set(r),
            ih,
            iz,
            k,
            d,
            state.at[:, 1:-1].set(w),
            horiz.at[:, 1:-1].set(h),
        )

    args = (state[:, 1:-1], km, div, horiz[:, 1:-1], rho[:, 1:-1])
    tend, new = _jit_parity(solve, *args)
    np.testing.assert_array_equal(tend[:, (0, -1)], 0.0)
    np.testing.assert_array_equal(new[:, (0, -1)], 0.0)
    np.testing.assert_array_equal(new[:, 1:-1], state[:, 1:-1] + dt * tend[:, 1:-1])
    vert, w_implicit = tmx.vdiff_vert_wind(dt, rho, ih, iz, km, div, state)
    np.testing.assert_allclose(
        tend[:, 1:-1] - vert[:, 1:-1], horiz[:, 1:-1] / rho[:, 1:-1], rtol=1e-13, atol=1e-15
    )
    mass = rho[:, 1:-1] / ih[:, 1:-1]
    drag = 2.0 * (
        km[:, 0] * iz[:, 0] * w_implicit[:, 1] + km[:, -1] * iz[:, -1] * w_implicit[:, -2]
    )
    imposed = (2.0 / 3.0) * (km[:, -1] * div[:, -1] - km[:, 0] * div[:, 0])
    np.testing.assert_allclose(
        jnp.sum(mass * vert[:, 1:-1], axis=1) + drag, imposed, atol=1e-14, rtol=0.0
    )
    _grads(solve, *args)


@pytest.mark.parametrize("solver", (1, 2))
def test_horizontal_wind_surface_stress_budget_grads_and_jit(solver):
    dzf = _row(1.1, 1.4, 1.8, 2.1)
    izh = _row(np.nan, 0.8, 0.7, 0.6, np.nan)
    rho = _row(0.8, 0.9, 1.0, 1.1)
    km = _row(np.nan, 0.4, 0.5, 0.6, np.nan)
    grad = _row(np.nan, 0.004, 0.008, -0.009, np.nan)
    horizontal = _row(-0.002, 0.005, -0.003, 0.007)
    dt = 0.2

    def solve(vn, d, stress, r):
        return tmx.vdiff_hor_wind(
            solver,
            dt,
            r,
            1.0 / dzf,
            izh,
            km,
            grad.at[:, 1:-1].set(d),
            jnp.array([0.4]),
            stress,
            horizontal,
            vn,
        )

    args = (_row(0.1, -0.2, 0.3, -0.5), grad[:, 1:-1], jnp.array([0.03]), rho)
    tend, new = _jit_parity(solve, *args)
    np.testing.assert_array_equal(new, args[0] + dt * tend)
    np.testing.assert_allclose(
        jnp.sum(rho * dzf * (tend - horizontal), axis=1), -args[2], atol=1e-14, rtol=0.0
    )
    _grads(solve, *args)


def test_shear_matches_tensor_invariants_grads_and_jit():
    g = jnp.array([[1.0, 1.0, 4.0], [2.0, 2.0, -1.0], [-2.0, -1.0, 3.0]])
    shear, div = _jit_parity(tmx.compute_shear, g)
    np.testing.assert_array_equal((shear, div), (90.0, 6.0))
    np.testing.assert_array_equal(tmx.compute_shear(g - g.T), (0.0, 0.0))
    _grads(tmx.compute_shear, g)


@pytest.mark.parametrize("constant", (False, True))
def test_full_level_viscosity_and_jit(constant):
    cfg = tmx.IconTmxConfig(use_km_const=constant, km_const=4.0, turb_prandtl=0.25)
    answers = _jit_parity(
        lambda *x: tmx.update_viscosity_diagnostics(cfg, *x),
        _row(1.0, 2.0, 3.0, 4.0, 5.0),
        _row(8.0, 7.0, 6.0, 5.0, 4.0),
        jnp.array([11.0]),
        jnp.array([12.0]),
    )
    np.testing.assert_array_equal(answers[0], _row(2.0, 3.0, 4.0, 4.0 if constant else 11.0))
    np.testing.assert_array_equal(answers[1], _row(7.0, 6.0, 5.0, 16.0 if constant else 12.0))


def test_column_energy_diagnostics_order_grads_and_jit():
    rho, dz, ghf = _row(1.0, 0.9, 0.8, 0.7), _row(1.0, 2.0, 3.0, 4.0), _row(4.0, 3.0, 2.0, 1.0)
    temp, increment = _row(220.0, 221.0, 222.0, 223.0), _row(0.2, -0.1, 0.4, -0.3)
    zero = jnp.zeros_like(temp)
    dt = 4.0

    def diagnose(new_t, dke):
        return tmx.update_column_energy_diagnostics(
            dt, rho, dz, ghf, zero, zero, zero, temp, zero, zero, zero, new_t, zero, zero, zero, dke
        )

    new_t = temp + increment
    ordered_dke = _row(1e16, 1.0, -1e16, 2.0)
    ctgzvi, dkevi, ievit = diagnose(new_t, ordered_dke)
    jit_ctgzvi, jit_dkevi, jit_ievit = jax.jit(diagnose)(new_t, ordered_dke)
    np.testing.assert_allclose(ctgzvi, jit_ctgzvi, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(dkevi, jit_dkevi)
    # Bound rounding at the scale of the energy sums before differencing.
    energy_atol = 4 * np.finfo(np.float64).eps * np.abs(ctgzvi) / dt
    np.testing.assert_array_less(np.abs(ievit - jit_ievit), energy_atol)
    expected = jnp.sum((constants.c_pd * new_t + constants.g_icon * ghf) * rho * dz, axis=1)
    np.testing.assert_allclose(ctgzvi, expected, rtol=1e-13)
    np.testing.assert_array_equal(dkevi, [2.0])
    expected = (constants.c_pd - constants.R_d_icon) * jnp.sum(increment * rho * dz, axis=1) / dt
    np.testing.assert_allclose(ievit, expected, atol=1e-10, rtol=1e-13)
    _grads(diagnose, new_t, _row(0.5, 0.6, 0.7, 0.8))


def _banked_inputs():
    with np.load(ORACLE / "banked" / "dt30.npz") as z:
        return {
            name.removeprefix("in_"): jnp.asarray(z[name][:1])
            for name in z.files
            if name.startswith("in_") and z[name].ndim >= 1
        }


@pytest.mark.parametrize("constant", (False, True))
def test_compute_column_diagnostics_and_jit(constant):
    f = _banked_inputs()
    cfg = tmx.IconTmxConfig(use_km_const=constant)
    mls = tmx.mixing_length_sq(
        f["dz_ic"], f["geopot_agl_ic"], f["area"], cfg.smag_constant, cfg.max_turb_scale
    )
    lf = tmx.louis_scaling_factor(f["area"])
    shear = f["mech_prod"][:, 1:] + 0.002
    div = jnp.full_like(shear, 0.003)
    keys = (
        "zf",
        "zh",
        "temp",
        "temp_virt",
        "pres",
        "rho",
        "wgtfac_c",
        "wgtfacq_c",
        "wgtfacq1_c",
        "inv_dz_ic",
    )
    diag = _jit_parity(
        lambda *x: tmx.compute_column_diagnostics(cfg, *x),
        *(f[k] for k in keys),
        shear,
        div,
        mls,
        lf,
        f["fract_land"],
        f["fract_ice"],
    )
    weight = f["wgtfac_c"][:, 1:-1]
    np.testing.assert_array_equal(
        diag["mech_prod"][:, 1:-1], weight * shear[:, 1:] + (1 - weight) * shear[:, :-1]
    )
    np.testing.assert_array_equal(diag["mech_prod"][:, (0, -1)], 0.0)
    np.testing.assert_array_equal(diag["div_c"], div)
    np.testing.assert_array_equal(diag["ghf"], f["zf"] - f["zh"][:, -1:])
    np.testing.assert_array_equal(diag["km_c"], tmx.eddy_viscosity_to_cell(cfg, diag["km_ic"]))
    assert np.isfinite(diag["kh_ic"]).all()


@pytest.mark.parametrize("with_co2", (False, True))
def test_column_step_reconstructs_winds_and_uses_diffused_moisture(with_co2):
    f = _banked_inputs()
    # A short, self-contained column keeps JIT and finite-difference probes small.
    f = {name: a[:, :5] if a.ndim == 2 else a for name, a in f.items()}
    nlev = 4
    full = {
        name: f[name][:, :nlev]
        for name in (
            "mair",
            "cvair",
            "qr",
            "qs",
            "qg",
            "qv",
            "qc",
            "qi",
            "temp",
            "rho",
            "u",
            "v",
            "dz",
            "zf",
        )
    }
    c = jnp.ones_like(full["u"])
    h = jnp.ones_like(f["inv_dz_ic"])
    cfg = tmx.IconTmxConfig(solver_type=2)
    dt = 30.0
    fluxes = {name: f[name] for name in ("evapotrans", "shfl", "ufts", "ufvs", "q_snocpymlt")}

    def step(uv):
        return tmx.tmx_column_step(
            cfg,
            dt,
            **fluxes,
            **{
                name: full[name]
                for name in ("mair", "cvair", "qr", "qs", "qg", "qv", "qc", "qi", "temp", "u", "v")
            },
            inv_dzh=f["inv_dz_ic"],
            inv_dzf=1.0 / full["dz"],
            kh_ic=h,
            km_c=c,
            ghf=full["zf"],
            rho_ic=h,
            div_c=0.002 * c,
            w=0.1 * h,
            rho_e=full["rho"],
            inv_dzf_e=1.0 / full["dz"],
            inv_dzh_e=f["inv_dz_ic"],
            km_ie=h,
            w_difference=0.01 * h,
            inv_dual_edge_length=jnp.array([0.003]),
            flux_dn_e=jnp.array([0.02]),
            tot_tend=0.001 * c,
            vn=uv,
            reconstruct_uv=lambda t: (t, -t),
            co2=(full["qv"], -f["evapotrans"]) if with_co2 else None,
        )

    out = _jit_parity(step, full["u"])
    np.testing.assert_array_equal(out["u"][0], out["vn"][0])
    np.testing.assert_array_equal(out["v"][0], -out["vn"][0])
    moist = tuple(out[name][1] for name in ("qv", "qc", "qi"))
    t, _ = tmx.vdiff_temperature(
        cfg,
        dt,
        full["mair"],
        f["inv_dz_ic"],
        h,
        full["zf"],
        f["shfl"],
        f["ufts"],
        f["ufvs"],
        *(full[k] for k in ("qr", "qs", "qg", "qv", "qc", "qi")),
        *moist,
        full["temp"],
    )
    heat, dke, t, ta = tmx.update_energy_tendencies(
        dt,
        cfg.dissipation_factor,
        full["mair"],
        full["cvair"],
        f["q_snocpymlt"],
        full["u"],
        out["u"][1],
        full["v"],
        out["v"][1],
        full["temp"],
        t,
    )
    np.testing.assert_array_equal(out["temp"], (t, ta))
    np.testing.assert_array_equal(out["heating"], heat)
    np.testing.assert_array_equal(out["dissip_ke"], dke)
    assert ("co2" in out) == with_co2
    if with_co2:
        np.testing.assert_array_equal(out["co2"], out["qv"])


def test_stage2_transcription_diff(monkeypatch):
    if not ICON.is_dir() and "ICON_TMX_SOURCE" not in os.environ:
        pytest.skip("pinned ICON source checkout is required for the transcription audit")
    monkeypatch.syspath_prepend(str(ORACLE))
    from check_transcription import check

    wrapper = (ORACLE / "oracle_wrapper.f90").read_text()
    check(ICON, wrapper)
    mutant = wrapper.replace(
        "rhs(jc,jk,jb) = 2._wp * inv_mair_ic", "rhs(jc,jk,jb) = 3._wp * inv_mair_ic"
    )
    assert mutant != wrapper
    with pytest.raises(ValueError, match="mo_vdf.f90:1708-1717"):
        check(ICON, mutant)


def _compare(*args):
    if not FIX.is_dir() and not DEV_FIX:
        pytest.skip("build stage-2 fixtures and set ICON_TMX_STAGE2_FIXTURES")
    env = dict(
        os.environ,
        XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    return subprocess.run(
        [sys.executable, str(ORACLE / "port" / "compare_port.py"), str(FIX), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
    )


@pytest.mark.parametrize("libm", (True, False))
def test_stage2_oracle_bitwise(libm):
    run = _compare("--stage2", *(("--libm",) if libm else ()))
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert "428 arrays, 428 BITWISE, 0 differ" in run.stdout


@pytest.mark.parametrize(
    "routine, output",
    (
        ("P1", "w_tend"),
        ("P2", "vn_tend"),
        ("P3", "shear"),
        ("P4", "km"),
        ("P5", "ctgzvi"),
        ("P6", "bruvais"),
        ("P7", "step_temp_tend"),
    ),
)
def test_stage2_oracle_rejects_each_mutant(routine, output):
    run = _compare("--libm", "--mutate-stage2", routine)
    assert run.returncode == 1, run.stdout[-4000:] + run.stderr[-4000:]
    assert f"default/{output}: DIFF" in run.stdout
    assert "RESULT port-vs-oracle " in run.stdout
