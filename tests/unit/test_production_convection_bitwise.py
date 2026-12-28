"""CPU fp64 convection outputs and carries, bit for bit those of an earlier commit.

The Sundqvist deck selects smooth Bechtold. The faithful arm selects
CUMASTRN with the same deck's IFS settings and defaults for the two
legacy-only overrides that CUMASTRN rejects. The MPAS production deck
selects Zhang–McFarlane. Each arm uses the public column entry point.

The reference commit is 986f299b92 (#3080).  Its arrays were then compared with those
stored at 65a8e07705: equal bit for bit, except dT_dt, dq_v_dt and dq_r_conv_dt of
bechtold_sundqvist, which the implicit transport of the change moved by at most
5.3e-12 relative.
"""

import contextlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from legoesm.atmosphere.physics.convection.tiedtke import tiedtke_convection
from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
    zhang_mcfarlane_convection,
)
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.driver.physics_pipeline import convection_config_for
from legoesm.driver.run_config_yaml import load_yaml_config
from scripts.run.run_amip import build_arg_parser, build_config_from_args
from tests._code_at_commit import arrays_at, assert_same_bits
from tests.atmosphere import test_bechtold_ifs_oracle as ifs_oracle
from tests.atmosphere import test_tiedtke_wrf_oracle as wrf_oracle

_ROOT = Path(__file__).resolve().parents[2]
_BASE = "986f299b92"
_CASES = {
    "bechtold_sundqvist": ifs_oracle._GROUPS,
    "bechtold_ifs": ifs_oracle._GROUPS,
    "zhang_mcfarlane_mpas": ifs_oracle._GROUPS,
    "tiedtke": ("F1", "F2"),
}


@contextlib.contextmanager
def _cpu_fp64():
    previous = get_policy()
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():
        set_policy(PrecisionPolicy.fp64())
        try:
            yield
        finally:
            set_policy(previous)


@pytest.fixture(autouse=True)
def cpu_fp64():
    with _cpu_fp64():
        yield


def _deck(name):
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(_ROOT / "config" / "amip" / name, parser))
    cfg = build_config_from_args(parser.parse_args([]))
    assert cfg.cloud_scheme != "icon_koe"
    return cfg, convection_config_for(cfg, grid_dx_m=ifs_oracle._DX)


def _call(case, group, *, koe_config=None):
    kwargs = {} if koe_config is None else {"icon_koe": True, "koe_config": koe_config}
    if case == "tiedtke":
        with np.load(wrf_oracle._FIX, allow_pickle=False) as fixture:
            inputs = wrf_oracle._inputs(fixture, group)
            dt = json.loads(str(fixture["meta"]))["dt"]
        inputs["land_frac"] = inputs.pop("land")
        return tiedtke_convection(**inputs, dt=dt, **kwargs)

    with np.load(ifs_oracle._FIX, allow_pickle=False) as fixture:
        columns = ifs_oracle._inputs(fixture, group)
        shf, lhf = (jnp.asarray(fixture[f"{group}_{key}"], dtype=jnp.float64)
                    for key in ("shf_up", "lhf_up"))
    T = columns["T"]
    args = tuple(columns[key] for key in ("T", "q", "p_full", "p_half", "u", "v"))
    carry = jnp.zeros_like(T)
    if case == "zhang_mcfarlane_mpas":
        cfg, conv = _deck("amip_production.yaml")
        assert conv.scheme == "zhang_mcfarlane"
        # The IFS columns carry no CAM PBL height. Use the host's cold-start seed.
        pblh = jnp.zeros_like(columns["land"])
        return zhang_mcfarlane_convection(
            *args, carry, cfg.dycore.dt, conv.zhang_mcfarlane,
            land_frac=columns["land"], pblh=pblh)

    cfg, conv = _deck("amip_sundqvist_l36.yaml")
    config = conv.bechtold
    assert conv.scheme == "bechtold" and not config.use_ifs_ascent
    if case == "bechtold_ifs":
        defaults = BechtoldConfig()
        config = config._replace(
            use_ifs_ascent=True, enable_cmt=defaults.enable_cmt,
            precip_efficiency=defaults.precip_efficiency)
    stoch = jnp.linspace(-1., 1., T.shape[0], dtype=T.dtype)
    return bechtold_convection(
        *args, carry, stoch, None, cfg.dycore.dt, config,
        shf_w_m2=shf, lhf_w_m2=lhf, land_frac=columns["land"],
        dT_dt_dyn=columns["ptenta"], dq_dt_dyn=columns["ptenqa"],
        dT_dt_rad=columns["ptent"] - columns["ptenta"], omega=columns["omega"],
        **kwargs,
    )


def _snapshot(result):
    output, *carries = result
    fields = output._asdict()
    # The KOE plume, the lightning diagnostics and the Kain-Fritsch energy
    # correction are None in these production configurations; the reference commit
    # has no energy correction yet.
    for name in ("icon_koe_convection", "lpi", "mlpi", "koi", "lfd", "energy_correction"):
        assert fields.pop(name, None) is None
    tree = {"output": fields, "carries": carries}
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree, is_leaf=lambda x: x is None)
    snapshot = {}
    for path, value in leaves:
        key = jax.tree_util.keystr(path)
        array = np.asarray("None" if value is None else value)
        if array.dtype.kind == "f":
            assert array.dtype == np.float64, key
            assert np.isfinite(array).all(), key
        snapshot[key] = array
    return snapshot


def _all_outputs():
    with _cpu_fp64():
        return {f"{case}/{group}/{key}": array
                for case, groups in _CASES.items() for group in groups
                for key, array in _snapshot(_call(case, group)).items()}


@pytest.fixture(scope="module")
def base_outputs(tmp_path_factory):
    return arrays_at(_BASE, __file__, "_all_outputs", tmp_path_factory.mktemp("base"),
                     paths=("scripts", "config"))


@pytest.mark.parametrize("case,groups", _CASES.items(), ids=_CASES)
def test_convection_matches_the_reference_commit(case, groups, base_outputs):
    active = False
    for group in groups:
        prefix = f"{case}/{group}/"
        result = _call(case, group)
        active |= np.any(np.asarray(result[0].convective_mask) > 0)
        assert_same_bits({prefix + key: array for key, array in _snapshot(result).items()},
                         {key: array for key, array in base_outputs.items()
                          if key.startswith(prefix)})
    assert active, case


@pytest.mark.parametrize("case,group", [("bechtold_ifs", "L32"), ("tiedtke", "F1")])
def test_koe_midlevel_weights_are_skipped_when_disabled(case, group, monkeypatch):
    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig
    from legoesm.atmosphere.physics.convection import _ifs_cuascent, tiedtke

    def unexpected_weight(*args, **kwargs):
        raise RuntimeError("KOE midlevel weight evaluated")

    if case == "bechtold_ifs":
        monkeypatch.setattr(_ifs_cuascent, "step_rel", unexpected_weight)
    else:
        # Tiedtke also uses step_rel for depth and convergence outside CUASC.
        ascent = tiedtke._wrf_cuasc

        def guard_ascent(*args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(tiedtke, "step_rel", unexpected_weight)
                return ascent(*args, **kwargs)

        monkeypatch.setattr(tiedtke, "_wrf_cuasc", guard_ascent)
    assert _call(case, group)[0].icon_koe_convection is None
    # Positive control: a nonzero KOE width must hit the same tripwire.
    with pytest.raises(RuntimeError, match="KOE midlevel weight evaluated"):
        _call(case, group, koe_config=IconCloudCoverConfig())
