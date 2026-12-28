"""A checkpoint records the ranges of its spec-collected scheme parameters, and a
load through other ranges is refused: a raw value has no meaning without its range."""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import pytest

from legoesm.ml.checkpoint_io import (
    CheckpointStructureError, deserialise_knob_aware, knob_record_path,
    load_checkpoint_or_fail)
from legoesm.ml.training import save_checkpoint
from legoesm.training.aimip_params import AIMIPClassicalParams, AIMIPTrainableBundle
from legoesm.training.trainable_params import ParamConstraint, TrainablePhysicsParams

jax.config.update("jax_enable_x64", True)
RADIUS = "atm.micro.MorrisonConfig.ice_nuc_radius"


def _params(lo=3e-6, hi=30e-6, name=RADIUS, tau_hi=9.0):
    schemes = TrainablePhysicsParams(
        raw_values={name: jnp.asarray(-1.05), "tau": jnp.asarray(2.0),
                    "cd": jnp.asarray([0.1, 0.2])},
        constraints=[ParamConstraint(name, lo, hi, "sigmoid"),
                     ParamConstraint("tau", 0.0, tau_hi, "softplus"),
                     ParamConstraint("cd", (0.0, 0.0), (1.0, 2.0), "sigmoid", (2,))])
    return AIMIPTrainableBundle(
        AIMIPClassicalParams.from_defaults(trainable=["cloud_rh_crit"]), schemes)


def _load(path, skeleton):
    return deserialise_knob_aware(path, skeleton), load_checkpoint_or_fail(path, skeleton)


def test_the_same_ranges_load(tmp_path):
    p = _params()
    save_checkpoint(p, tmp_path / "c.eqx")
    for back in _load(tmp_path / "c.eqx", _params(tau_hi=5.0)):   # a softplus has no range
        assert back.schemes.raw_values[RADIUS] == p.schemes.raw_values[RADIUS]


@pytest.mark.parametrize("other", [dict(lo=0.5e-6), dict(name="radius")])
def test_a_moved_range_or_another_parameter_is_refused(tmp_path, other):
    """Read as 0.5-30 micrometres, the raw value of 10 would be 8.1 unsaid."""
    save_checkpoint(_params(), tmp_path / "c.eqx")
    with pytest.raises(ValueError, match="other scheme parameters.*ice_nuc_radius"):
        deserialise_knob_aware(tmp_path / "c.eqx", _params(**other))
    with pytest.raises(CheckpointStructureError, match="ice_nuc_radius"):
        load_checkpoint_or_fail(tmp_path / "c.eqx", _params(**other))


def test_a_record_from_before_loads_with_a_warning(tmp_path, caplog):
    save_checkpoint(_params(), tmp_path / "c.eqx")
    side = knob_record_path(tmp_path / "c.eqx")
    rec = json.loads(side.read_text())
    assert rec.pop("scheme_ranges")["cd"] == ["sigmoid", [0.0, 0.0], [1.0, 2.0]]
    side.write_text(json.dumps(rec))
    _load(tmp_path / "c.eqx", _params(lo=0.5e-6))
    assert "names no ranges of the scheme parameters" in caplog.text
