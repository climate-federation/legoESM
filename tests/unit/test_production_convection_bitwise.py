"""CPU fp64 convection outputs and carries banked at 65a8e07705.

The Sundqvist deck selects smooth Bechtold. The faithful arm selects
CUMASTRN with the same deck's IFS settings and defaults for the two
legacy-only overrides that CUMASTRN rejects. The MPAS production deck
selects Zhang–McFarlane. Each arm uses the public column entry point.

Renewed in #3080: dT_dt and dq_v_dt of bechtold_sundqvist (all groups) and its
dq_r_conv_dt (L32, STRESS). The implicit transport now solves for the change,
which moves these by at most 5.3e-12 relative. Every other array is as banked.
"""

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
from tests.atmosphere import test_bechtold_ifs_oracle as ifs_oracle
from tests.atmosphere import test_tiedtke_wrf_oracle as wrf_oracle

_ROOT = Path(__file__).resolve().parents[2]
_BASE = "65a8e077058cad07f5c6690ae512d6eae6a3c038"
_BANK = Path(__file__).with_name("fixtures") / "production_convection_65a8e07705.npz"
_CASES = {
    "bechtold_sundqvist": ifs_oracle._GROUPS,
    "bechtold_ifs": ifs_oracle._GROUPS,
    "zhang_mcfarlane_mpas": ifs_oracle._GROUPS,
    "tiedtke": ("F1", "F2"),
}


@pytest.fixture(autouse=True)
def cpu_fp64():
    previous = get_policy()
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():
        set_policy(PrecisionPolicy.fp64())
        try:
            yield
        finally:
            set_policy(previous)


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
    # correction postdate the baseline and must be absent in these production
    # configurations.
    for name in ("icon_koe_convection", "lpi", "mlpi", "koi", "lfd", "energy_correction"):
        assert fields.pop(name) is None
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


@pytest.mark.parametrize("case,groups", _CASES.items(), ids=_CASES)
def test_convection_matches_merge_base(case, groups):
    with np.load(_BANK, allow_pickle=False) as bank:
        assert bank["commit"].item() == _BASE
        active = False
        for group in groups:
            prefix = f"{case}/{group}/"
            result = _call(case, group)
            active |= np.any(np.asarray(result[0].convective_mask) > 0)
            actual = _snapshot(result)
            expected = {key.removeprefix(prefix) for key in bank.files if key.startswith(prefix)}
            assert actual.keys() == expected, prefix
            for key, array in actual.items():
                ref = bank[prefix + key]
                label = prefix + key
                assert array.shape == ref.shape and array.dtype == ref.dtype, label
                assert array.tobytes() == ref.tobytes(), label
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
