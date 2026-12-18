"""#2708: a YAML true/false on a float ExperimentConfig field is refused, not
read as 1.0/0.0 by the float() coercions in validate_strict and the
physics-pipeline resolvers; plain ints stay accepted."""
from __future__ import annotations

import pytest

from legoesm.driver.config import (
    FLOAT_FIELDS,
    ExperimentConfig,
    refuse_bool_floats,
)
from legoesm.driver.physics_pipeline import (
    build_physics_pipeline,
    gwd_config_for,
    thread_morrison_scalars,
    turbulence_config_for,
)

_FLOATS = sorted(FLOAT_FIELDS)


def test_float_field_list_is_not_vacuous():
    assert len(_FLOATS) > 100
    assert {"hines_launch_p", "e3sm_cam_effgw_cm"} <= set(_FLOATS)  # float, float|None
    assert "days" not in _FLOATS and "gravity_wave_drag" not in _FLOATS


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("field", _FLOATS)
def test_validate_strict_refuses_bool(field, value):
    with pytest.raises(ValueError, match=f"'{field}'.*must be numbers"):
        ExperimentConfig(**{field: value}).validate_strict()


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("route, field", [
    (gwd_config_for, "hines_launch_p"),
    (gwd_config_for, "mcfarlane_k_wave"),
    (gwd_config_for, "e3sm_cam_effgw"),
    (turbulence_config_for, "louis_Ri_crit"),
    (turbulence_config_for, "clubb_trop_cloud_top_press"),
    (lambda c: thread_morrison_scalars(c, "morrison", None),
     "morrison_autocon_fact"),
    (lambda c: build_physics_pipeline(None, None, c), "ice_thickness_m"),
])
def test_resolvers_refuse_bool(route, field, value):
    """Resolvers refuse it too, for callers that skip validate_strict."""
    cfg = ExperimentConfig(gravity_wave_drag="hines", turbulence="louis",
                           **{field: value})
    with pytest.raises(ValueError, match=f"'{field}'.*must be numbers"):
        route(cfg)


def test_ints_still_accepted():
    cfg = ExperimentConfig(gravity_wave_drag="hines", turbulence="louis",
                           hines_launch_p=70000, louis_Ri_crit=1)
    refuse_bool_floats(cfg)
    assert gwd_config_for(cfg).hines.launch_p == 70000.0
    assert turbulence_config_for(cfg).louis.Ri_crit == 1.0
