"""A checkpoint records the ranges of its spec-collected scheme parameters, and a
load through other ranges is refused: a raw value has no meaning without its range."""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.ml.checkpoint_io import (
    CheckpointStructureError, deserialise_knob_aware, knob_record, knob_record_path,
    load_checkpoint_or_fail, write_knob_record)
from legoesm.ml.training import save_checkpoint
from legoesm.training.aimip_params import AIMIPClassicalParams, AIMIPTrainableBundle
from legoesm.training.trainable_params import ParamConstraint, TrainablePhysicsParams

jax.config.update("jax_enable_x64", True)
RADIUS = "atm.micro.MorrisonConfig.ice_nuc_radius"


def _params(lo=3e-6, hi=30e-6, name=RADIUS, tau_hi=9.0, raw=-1.05):
    schemes = TrainablePhysicsParams(
        raw_values={name: jnp.asarray(raw), "tau": jnp.asarray(2.0),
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


def test_a_model_with_scheme_parameters_alone_is_protected_too(tmp_path):
    save_checkpoint(_params().schemes, tmp_path / "c.eqx")
    assert _load(tmp_path / "c.eqx", _params().schemes)
    with pytest.raises(ValueError, match="ice_nuc_radius"):
        deserialise_knob_aware(tmp_path / "c.eqx", _params(lo=0.5e-6).schemes)
    knob_record_path(tmp_path / "c.eqx").unlink()
    with pytest.raises(ValueError, match="no record beside .*c.eqx names ranges"):
        deserialise_knob_aware(tmp_path / "c.eqx", _params().schemes)


def test_numpy_bounds_and_one_name_with_two_ranges():
    same = _params(lo=np.float32(0.5), hi=np.int64(4)).schemes
    assert knob_record((same, same))["scheme_ranges"][RADIUS] == ["sigmoid", 0.5, 4]
    with pytest.raises(ValueError, match="two ranges in one model"):
        knob_record((same, _params().schemes))


@pytest.mark.parametrize("old", ["no key", "no record"])
def test_unknown_ranges_are_refused_until_a_record_names_them(tmp_path, old):
    p = _params()
    save_checkpoint(p, tmp_path / "c.eqx")
    side = knob_record_path(tmp_path / "c.eqx")
    rec = json.loads(side.read_text())
    ranges = rec.pop("scheme_ranges")
    assert ranges["cd"] == ["sigmoid", [0.0, 0.0], [1.0, 2.0]] and ranges["tau"] == ["softplus"]
    side.unlink() if old == "no record" else side.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="names ranges for this model's 3 scheme parameters"):
        deserialise_knob_aware(tmp_path / "c.eqx", p)
    with pytest.raises(CheckpointStructureError, match="write_knob_record"):
        load_checkpoint_or_fail(tmp_path / "c.eqx", p)
    write_knob_record(p, tmp_path / "c.eqx")
    for back in _load(tmp_path / "c.eqx", _params(raw=0.0)):
        assert back.schemes.raw_values[RADIUS] == p.schemes.raw_values[RADIUS] == -1.05


def test_scheme_parameters_the_model_does_not_have_are_refused(tmp_path):
    """Equinox stops at the skeleton's last leaf and would drop them unsaid."""
    save_checkpoint(_params(), tmp_path / "c.eqx")
    with pytest.raises(ValueError, match="ice_nuc_radius"):
        deserialise_knob_aware(tmp_path / "c.eqx", _params().classical)
