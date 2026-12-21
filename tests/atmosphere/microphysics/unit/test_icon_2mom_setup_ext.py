"""Remaining ICON setup routines against the banked public and access oracles."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.microphysics import _icon_2mom as kernel
from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup
from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches

PV = Path(__file__).resolve().parents[4] / ".physics-validator/icon_oracle/sb2m"
FIX = PV / "rem_b/banked/setup"
GAPS = Path(__file__).with_name("icon_2mom_setup_ext_smooth_gaps.json")
SPECIES = tuple(tables.PARTICLES)
MASS_COEFFICIENTS = {
    k: np.array([tables.PARTICLES[s][k] for s in SPECIES])[:, None] for k in ("a_geo", "b_geo")
}
STATE_CASES = ("mass", "norm", "lwf", "mue")
SWITCH_CASES = (
    ("norm", "positive_part_rel_width"),
    ("norm", "limiter_rel_width"),
    ("lwf", "positive_part_rel_width"),
    ("lwf", "limiter_rel_width"),
)
PARTICLE_FIELDS = (
    "nu",
    "mu",
    "x_max",
    "x_min",
    "a_geo",
    "b_geo",
    "a_vel",
    "b_vel",
    "lwf_cnorm1",
    "lwf_cnorm2",
    "lwf_cnorm3",
)
CCN_FIELDS = ("ncn0", "nmin", "lsigs", "r2", "etas", "wcb_min", "z0", "z1e")


def _read(name):
    with np.load(FIX / f"setup_{name}.npz", allow_pickle=False) as bank:
        return dict(bank)


def _same_bits(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _fit(fit):
    return dict(zip(PARTICLE_FIELDS[-3:], fit.T[..., None], strict=True))


def _rain():
    return {f"cmu{i}": tables.COEFFICIENTS[f"rain_coeffs_cmu{i}"] for i in range(5)}


def _call_state(name, z, widths, *, perturbed=None):
    sw = Switches(widths)
    if name == "norm":
        d = z["norm_d"] if perturbed is None else perturbed
        return setup.particle_normdiameter(_fit(z["fit"]), d, sw)
    if name == "lwf":
        liquid, q = (z["l"], z["q"]) if perturbed is None else perturbed
        return setup.particle_lwf_idx(liquid, q, z["i"], z["j"], sw)
    d = z["rain_d"] if perturbed is None else perturbed
    return setup.rain_mue_dm_relation(_rain(), d, sw)


def _bitwise_state():
    sys.path.insert(0, str(PV / "port"))
    from compare_port import glibc_hook

    jax.config.update("jax_enable_x64", True)
    kernel._exp = glibc_hook("exp", 1)
    kernel._log = glibc_hook("log", 1)
    kernel._tanh = glibc_hook("tanh", 1)
    setup._log10 = glibc_hook("log10", 1)
    z = {k: jnp.asarray(v) for k, v in _read("state").items()}
    for name in STATE_CASES:
        if name == "mass":
            actual = jax.jit(setup.particle_mass)(MASS_COEFFICIENTS, z["mass_d"])
        else:
            actual = jax.jit(lambda x: _call_state(name, x, kernel.ICON_2MOM_HARD_LIMIT))(z)
        try:
            _same_bits(actual, z[name])
        except AssertionError as error:
            raise AssertionError(f"{name} hard-limit mismatch") from error
        print(f"BITWISE {name} {actual.size}")


def test_traced_hard_limit_is_bitwise():
    env = dict(
        os.environ,
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
    )
    result = subprocess.run(
        [sys.executable, __file__], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("BITWISE ") == len(STATE_CASES)


def test_default_setup_inputs_are_from_icon():
    z = _read("state")
    _same_bits([[tables.PARTICLES[s][k] for k in PARTICLE_FIELDS] for s in SPECIES], z["particles"])
    _same_bits(list(_rain().values()), z["rain"])


def test_gamma_moments_and_average():
    z = _read("host")
    for row, args, expected, explog in zip(
        z["moment_cases"],
        z["moment_args"][z["moment_cases"][:, 1].astype(int)],
        z["moments"],
        z["explog"],
        strict=True,
    ):
        sp, n, fexp, mass = row
        p = tables.PARTICLES[SPECIES[int(sp) - 1]]
        _same_bits(
            [
                setup.fracmoment_gamma(p, float(fexp)),
                setup.lambda_gamma(p, float(mass)),
                setup.D_average_factor(p),
                setup.momarg_coll(p, int(n), *map(float, args)),
                *setup.momargs_coll_gam(p, int(n)),
            ],
            expected,
        )
        _same_bits(setup.fracmoment_gamma_explog(p, float(fexp)), explog)


def test_private_collision_helpers():
    z = _read("host")
    for (a, b, n, m), expected in zip(z["helper_cases"], z["collision_helpers"], strict=True):
        pa, pb = (tables.PARTICLES[SPECIES[i - 1]] for i in (a, b))
        n, m = int(n), int(m)
        _same_bits(
            [
                setup.coll_delta_aa_pm_fix(pa, pb, n, m),
                setup.coll_delta_ab_pm_fix(pa, pb, n, m),
                setup.coll_theta_aa_pm_fix(pa),
                setup.coll_theta_ab_pm_fix(pa, pb),
                setup.coll_delta_aa_pm_bfull_fix(pa, pb, n, m),
                setup.coll_delta_bb_pm_bfull_fix(pa, pb, n, m),
                setup.coll_delta_ab_pm_bfull_fix(pa, pb, n, m),
                setup.coll_theta_aa_pm_bfull_fix(pa),
                setup.coll_theta_bb_pm_bfull_fix(pb, m),
                setup.coll_theta_ab_pm_bfull_fix(pa, pb, m),
            ],
            expected,
        )


@pytest.mark.parametrize("bfull", [False, True])
def test_public_collision_setup(bfull):
    z = _read("host")
    fn = setup.setup_particle_coll_pm_type1_bfull if bfull else setup.setup_particle_coll_pm_type1
    for (a, b), expected in zip(z["pairs"], z["collisions"][int(bfull)], strict=True):
        pa, pb = (tables.PARTICLES[SPECIES[i - 1]] for i in (a, b))
        result = fn(pa, pb)
        fields = (
            "moma",
            "momb",
            "delta_aa",
            "delta_bb",
            "delta_ab",
            "theta_aa",
            "theta_bb",
            "theta_ab",
            "lamfakt_a",
            "lamfakt_b",
        )
        assert set(fields) == result.keys()
        values = np.concatenate([np.ravel(result[field], order="F") for field in fields])
        _same_bits(values, expected)


def test_cloud_setup():
    z = _read("host")
    for (mu, nu, x_max), (k_au, k_sc, c_z) in zip(
        z["cloud_parameters"], z["autoconversion"], strict=True
    ):
        cloud = dict(tables.PARTICLES["cloud"], mu=float(mu), nu=float(nu), x_max=float(x_max))
        # Supply c_z as ICON's caller does and independently verify the shared input.
        _same_bits(tables._moment_gamma(cloud, 2), c_z)
        actual = setup.setup_cloud_autoconversion_sb(cloud, {"c_z": float(c_z)})
        _same_bits([actual["k_au"], actual["k_sc"]], [k_au, k_sc])


def test_computed_default_cloud_setup_matches_existing_coefficients(monkeypatch):
    cloud = tables.PARTICLES["cloud"]
    expected = tables._PC["cloud"]
    monkeypatch.delitem(tables._PC, "cloud")
    actual = setup.setup_cloud_autoconversion_sb(cloud, {"c_z": tables._moment_gamma(cloud, 2)})
    for key in ("k_au", "k_sc"):
        _same_bits(actual[key], expected[key])


def test_ccn_cloud_type():
    z = _read("host")
    for (has_n, has_cfg, code, n_cn0, wcb), expected in zip(z["ccn_cases"], z["ccn"], strict=True):
        ccn, cloud, coeffs = setup.set_ccn_cloud_type(
            ccn_type=int(code) if has_cfg else None,
            n_cn0=float(n_cn0) if has_n else None,
            wcb_min=float(wcb),
        )
        _same_bits([ccn, cloud, *(coeffs[k] for k in CCN_FIELDS)], expected)
    with pytest.raises(ValueError, match="Invalid value for ccn_type"):
        setup.set_ccn_cloud_type(ccn_type=int(z["invalid_ccn"]), wcb_min=tables._CCN["wcb_min"])


def _diagnostics():
    return np.array([list(setup.setup_diag_coeffs(tables.PARTICLES[s]).values()) for s in SPECIES])


def test_diag_coeffs():
    _same_bits(_diagnostics(), _read("host")["diag"])


def test_mutant_control(monkeypatch):
    expected = _read("host")["diag"]
    _same_bits(_diagnostics(), expected)
    monkeypatch.setattr(setup, "_DIAG_KINETIC_FACTOR", setup._DIAG_KINETIC_FACTOR * (1 + 2**-50))
    actual = _diagnostics()
    with pytest.raises(AssertionError):
        _same_bits(actual, expected)
    assert np.all(actual.view(np.uint64) != expected.view(np.uint64))


def _widths(field):
    defaults = kernel.icon_2mom_widths()
    if field == "all_default":
        return defaults
    return dict(kernel.ICON_2MOM_HARD_LIMIT, **{field: defaults[field]})


def _gap(name, field, z):
    return np.abs(np.asarray(_call_state(name, z, _widths(field))) - z[name])


@pytest.mark.parametrize(
    "name,field", SWITCH_CASES + tuple((n, "all_default") for n in ("norm", "lwf"))
)
def test_smooth_gap_per_case(name, field):
    jax.config.update("jax_enable_x64", True)
    z = _read("state")
    actual = np.asarray(_call_state(name, z, _widths(field)))
    assert np.all((actual >= 0.0) & (actual <= 1.0))
    measured = np.abs(actual - z[name])
    recorded = np.array(json.loads(GAPS.read_text())[f"{name}.{field}"])
    np.testing.assert_allclose(measured, recorded, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(measured > 1e-12, recorded > 1e-12)
    assert np.any(recorded > 1e-12)


def test_rain_shape_default_matches_hard_bitwise():
    jax.config.update("jax_enable_x64", True)
    z = _read("state")
    default = _call_state("mue", z, kernel.icon_2mom_widths())
    hard = _call_state("mue", z, kernel.ICON_2MOM_HARD_LIMIT)
    _same_bits(default, hard)


def test_rain_shape_is_c1_at_threshold():
    jax.config.update("jax_enable_x64", True)
    coeffs = _rain()
    threshold = coeffs["cmu3"]
    sw = Switches(kernel.icon_2mom_widths())

    @jax.jit
    def shape(diameter):
        return setup.rain_mue_dm_relation(coeffs, diameter, sw)

    slope = jax.grad(shape)
    at_join = shape(threshold)
    _same_bits(at_join, coeffs["cmu4"])
    np.testing.assert_array_equal(slope(threshold), 0.0)

    # Keep tanh near its origin and sample inside the former default blend band.
    offset = 0.005 / abs(coeffs["cmu2"])
    for side in (-1, 1):
        d = threshold + side * offset
        closer = threshold + side * offset / 2
        value_gap = shape(d) - at_join
        slope_at_d = slope(d)
        slope_closer = slope(closer)
        # The local one-sided difference stays on its own branch.
        step = side * offset / 1000
        fd = (shape(d + step) - shape(d)) / step
        assert np.isfinite([slope_at_d, slope_closer]).all()
        assert value_gap != 0 and slope_at_d != 0
        np.testing.assert_allclose(fd, slope_at_d, rtol=1e-3, atol=0)
        # Distances to the shared value and slope shrink quadratically and linearly.
        np.testing.assert_allclose(shape(closer) - at_join, value_gap / 4, rtol=1e-3, atol=0)
        np.testing.assert_allclose(slope_closer, slope_at_d / 2, rtol=1e-3, atol=0)


@pytest.mark.parametrize("name,field", SWITCH_CASES + (("mass", "unlimited"),))
def test_state_gradients_at_default(name, field):
    jax.config.update("jax_enable_x64", True)
    z = _read("state")
    z_jax = {k: jnp.asarray(v) for k, v in z.items()}
    if name == "mass":
        inputs = jnp.asarray(z["mass_d"])

        def evaluate(shift):
            return setup.particle_mass(MASS_COEFFICIENTS, inputs * (1 + shift)) / z_jax["mass"]
    else:
        width = kernel.icon_2mom_widths()
        if name == "lwf":
            inputs = jnp.stack([z["l"], z["q"]])
        else:
            inputs = z_jax["norm_d"]
        active = np.flatnonzero(_gap(name, field, z).ravel() > 1e-12)
        assert active.size > 0

        def evaluate(shift):
            perturbed = inputs * (1 + shift)
            value = _call_state(name, z_jax, width, perturbed=perturbed)
            return value.ravel()[active]

    f = jax.jit(evaluate)
    u = jnp.zeros_like(inputs)
    gradient = np.asarray(jax.grad(lambda x: f(x).sum())(u))
    assert np.isfinite(gradient).all() and np.any(gradient != 0)
    try:
        check_grads(f, (u,), order=1, modes=["fwd", "rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    except AssertionError:
        from tests.atmosphere.microphysics.unit.test_icon_2mom_smooth import _jvp_sweep, _vjp_sweep

        for sweep in (_jvp_sweep, _vjp_sweep):
            errors = sweep(f, u)
            assert min(errors[1:]) <= 1e-3 and errors[0] > errors[1] > errors[2], errors


def test_fixture_compare_cli_rejects_mutation(tmp_path):
    runner = PV / "rem_b/run_setup.py"
    cmd = [sys.executable, str(runner), "compare"]
    for name in ("state", "host"):
        np.savez(tmp_path / f"setup_{name}.npz", **_read(name))
    equal = subprocess.run(
        [*cmd, str(FIX), str(tmp_path)], capture_output=True, text=True, timeout=30
    )
    assert equal.returncode == 0, equal.stdout + equal.stderr
    z = _read("host")
    z["diag"][0, 0] = np.nextafter(z["diag"][0, 0], np.inf)
    np.savez(tmp_path / "setup_host.npz", **z)
    different = subprocess.run(
        [*cmd, str(FIX), str(tmp_path)], capture_output=True, text=True, timeout=30
    )
    assert different.returncode == 4 and "setup_host.npz:diag" in different.stdout


if __name__ == "__main__":
    _bitwise_state()
