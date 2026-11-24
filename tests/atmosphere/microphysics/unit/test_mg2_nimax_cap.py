"""CAM6 MG2 nimax cap on the ice-number tendency (micro_mg2_0.F90:1971-1976),
``MorrisonConfig.mg2_nimax_cap`` (default off): RULE 5 tests of
:func:`morrison.mg2_nimax_cap` (hard limit = MG2, gap per case at the default
width, gradient at the default), the scheme wiring, and the config/CLI path.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    MorrisonConfig,
    ThompsonConfig,
    apply_microphysics_experiment_flags,
)
from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics.morrison import (  # noqa: E402
    mg2_nimax_cap,
    morrison_microphysics,
)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.thermo import saturation_vapor_pressure_ice_goff_gratch  # noqa: E402
from tests.atmosphere.microphysics.unit.test_morrison_cirrus_nucleation import (  # noqa: E402
    _cfg,
    _run,
)

DT = 600.0
W_DEFAULT = MorrisonConfig._field_defaults["mg2_nimax_cap_width"]

# (nitend [1/(kg s)], ni [1/kg], nimax [1/kg]) at dt = 600 s
CASES = (
    (100.0, 1.0e4, 2.0e4),                   # binds, far outside the band
    (10.0, 1.0e4, 2.0e4),                    # does not bind
    (-5.0, 1.0e4, 0.0),                      # negative tendency, outside the switches
    ((1.0e4 + 0.1) / DT, 1.0e4, 2.0e4),      # inside the band of the min
    (1.0, 0.0, 0.0),                         # nothing present, switches closed
    (1.0, 1.0e4 + 0.2, 1.0e4),               # room slightly negative (band of the max)
    (1.0e-4, 5.0e3, 5.0e3),                  # room 0, tiny source (both bands)
)


def _mg2_fortran(nitend, ni, nimax, dt):
    """micro_mg2_0.F90:1974-1976, written as the Fortran if-block."""
    hit = (nitend > 0.0) & (ni + nitend * dt > nimax)
    return np.where(hit, np.maximum(0.0, (nimax - ni) / dt), nitend)


def _arrays():
    a = np.asarray(CASES)
    return a[:, 0], a[:, 1], a[:, 2]


def test_hard_limit_is_mg2():
    nt, ni, nm = _arrays()
    got = np.asarray(mg2_nimax_cap(jnp.asarray(nt), jnp.asarray(ni), jnp.asarray(nm), DT, 0.0))
    np.testing.assert_allclose(got, _mg2_fortran(nt, ni, nm, DT), rtol=1e-12, atol=1e-15)


# per case |default - hard| [1/(kg s)], measured 2026-11-24 at width 1 /kg, dt 600 s
GAPS = (0.0, 0.0, 0.0, 0.00013333333333420683, 0.00020833333333333335,
        7.49999999996362e-05, 5.768749999999999e-05)


def test_default_gap_per_case():
    nt, ni, nm = _arrays()
    soft = np.asarray(mg2_nimax_cap(jnp.asarray(nt), jnp.asarray(ni), jnp.asarray(nm),
                                    DT, W_DEFAULT))
    gaps = np.abs(soft - _mg2_fortran(nt, ni, nm, DT))
    print("nimax gaps", repr(tuple(float(g) for g in gaps)))
    np.testing.assert_allclose(gaps, GAPS, rtol=1e-6, atol=1e-12)
    # never more than width/8 per kg on the post-step number
    assert np.all(gaps * DT <= W_DEFAULT / 8.0 * (1.0 + 1e-12))


@pytest.mark.parametrize("case", [3, 5, 6, 0, 1])
def test_gradient_at_default(case):
    nt, ni, nm = (jnp.asarray(v) for v in CASES[case])

    def f(nitend, n_i, n_max):
        return mg2_nimax_cap(nitend, n_i, n_max, DT, W_DEFAULT)

    check_grads(f, (nt, ni, nm), order=2, modes=("fwd", "rev"), eps=1e-6)
    g = jax.grad(f, argnums=(0, 1, 2))(nt, ni, nm)
    assert all(np.isfinite(float(x)) for x in g)
    assert any(float(x) != 0.0 for x in g)


# ------------------------------------------------------------ in the scheme
def _mixed(cfg, naai=1.0e3, rhi=1.3):
    """The cirrus fixture's layout at 245-251 K, ice-supersaturated, no ice yet:
    Cooper's crystals (~1e4 /kg) exceed nimax = naai*icldm = 400 /kg."""
    T = jnp.asarray([[245.0, 249.0, 251.0], [247.0, 250.0, 251.0]])
    p_half = jnp.asarray([[3.0e4, 3.3e4, 3.6e4, 3.9e4]] * 2)
    p = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    rho = p / (C.R_d * T)
    esi = saturation_vapor_pressure_ice_goff_gratch(T)
    q_v = rhi * C.epsilon * esi / (p - (1 - C.epsilon) * esi)
    z = jnp.zeros_like(T)
    hyd = HydrometeorState(q_c=z, q_r=z, q_i=z, q_s=z, q_g=z, N_c=z + 1e8, N_r=z, N_i=z, N_s=z)
    dz = (p_half[:, 1:] - p_half[:, :-1]) / (C.g * rho)
    return morrison_microphysics(T, q_v, hyd, p, p_half, rho, dz, DT, cfg,
                                 cloud_fraction=jnp.full_like(T, 0.4),
                                 relvar=jnp.ones_like(T), naai=jnp.full_like(T, naai))


def test_switch_defaults_off_and_width_unread_when_off():
    assert MorrisonConfig._field_defaults["mg2_nimax_cap"] is False
    base = _cfg("cam6_liu_penner")
    a = _mixed(base)
    b = _mixed(base._replace(mg2_nimax_cap_width=0.37))
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_cap_binds_in_the_scheme():
    base = _cfg("cam6_liu_penner")
    off = np.asarray(_mixed(base).dN_i_dt)
    on = np.asarray(_mixed(base._replace(mg2_nimax_cap=True, mg2_nimax_cap_width=0.0)).dN_i_dt)
    print("dN_i_dt off", off, "on", on)
    assert np.all(on <= off + 1e-12 * np.abs(off).max())
    assert np.any(on < 0.5 * off)


def test_refused_without_naai():
    with pytest.raises(ValueError, match="mg2_nimax_cap=True needs"):
        _run(_cfg("fixed")._replace(mg2_nimax_cap=True))


# ------------------------------------------------------------ config wiring
def test_config_and_cli_wiring():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args

    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars

    assert ExperimentConfig._field_defaults["morrison_mg2_nimax_cap"] is False
    assert (ExperimentConfig._field_defaults["morrison_mg2_nimax_cap_width"]
            == MorrisonConfig._field_defaults["mg2_nimax_cap_width"])
    base = MorrisonConfig()
    assert apply_microphysics_experiment_flags(
        base, "morrison", morrison_mg2_nimax_cap=True).mg2_nimax_cap is True
    with pytest.raises(ValueError, match="morrison_mg2_nimax_cap"):
        apply_microphysics_experiment_flags(ThompsonConfig(), "thompson",
                                            morrison_mg2_nimax_cap=True)
    with pytest.raises(TypeError, match="bool"):
        apply_microphysics_experiment_flags(base, "morrison", morrison_mg2_nimax_cap="true")
    assert thread_morrison_scalars(ExperimentConfig(microphysics="morrison"),
                                   "morrison", base) is base
    leaf = thread_morrison_scalars(ExperimentConfig(
        microphysics="morrison", morrison_mg2_nimax_cap=True,
        morrison_mg2_nimax_cap_width=0.0), "morrison", base)
    assert leaf.mg2_nimax_cap is True and leaf.mg2_nimax_cap_width == 0.0
    errs = " ".join(_errors(ExperimentConfig(microphysics="morrison",
                                             morrison_mg2_nimax_cap=True)))
    assert "cam6_liu_penner" in errs
    errs = " ".join(_errors(ExperimentConfig(microphysics="morrison",
                                             morrison_mg2_nimax_cap_width=0.5)))
    assert "silently inert" in errs

    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--morrison-mg2-nimax-cap", "--morrison-mg2-nimax-cap-width", "0"]), parser))
    assert on.morrison_mg2_nimax_cap is True and on.morrison_mg2_nimax_cap_width == 0.0
    off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert off.morrison_mg2_nimax_cap is False
    assert off.morrison_mg2_nimax_cap_width == W_DEFAULT


def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return [str(e)]
    return []
