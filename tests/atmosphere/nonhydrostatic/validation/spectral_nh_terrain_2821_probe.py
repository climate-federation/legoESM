"""Issue #2821 paired SLURM measurement and deliberate baseline controls.

Run named tests explicitly; test_before must FAIL on the archived baseline.
Protocol and archive preparation: spectral_nh_terrain_2821_preregister.md.
Outputs belong to the user-specified report folder, never the source tree.
"""
import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, set_policy
from tests.atmosphere.nonhydrostatic.integration import test_spectral_nh_terrain_balance_2821 as probe

ROOT = Path('/scratch/b/b381103/issue_logs/campaign_2026-12-24/i2821')


def baseline_module():
    spec = importlib.util.spec_from_file_location('i2821_baseline', ROOT / 'spectral_nh_baseline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('nmax', [21, 42])
@pytest.mark.parametrize('height', [1000.0, 2000.0])
def test_before(nmax, height):
    set_policy(PrecisionPolicy.fp64())
    model, state = probe.terrain_case(nmax, height, module=baseline_module())
    result = probe.measure(model, state)
    assert max(result['max_abs_u'], result['max_abs_v']) < 0.1, result


@pytest.mark.parametrize('nmax', [21, 42])
@pytest.mark.parametrize('height', [1000.0, 2000.0])
@pytest.mark.parametrize('semi_implicit', [False, True])
@pytest.mark.parametrize('profile', ['constant', 'isothermal', 'moving'])
def test_measure_pair(nmax, height, semi_implicit, profile):
    set_policy(PrecisionPolicy.fp64())
    records = []
    initial = None
    key = f'{nmax}-{int(height)}-{int(semi_implicit)}-{profile}'
    for arm, module in [('baseline', baseline_module()), ('candidate', probe.sn)]:
        model, state = probe.terrain_case(nmax, height, module=module,
            isothermal=profile == 'isothermal', moving=profile == 'moving',
            semi_implicit=semi_implicit)
        arrays = {f.name: np.asarray(f.data) for f in state}
        if initial is None:
            initial = {name: a.tobytes() for name, a in arrays.items()}
        else:
            for name, array in arrays.items():
                assert initial[name] == array.tobytes(), (key, name)
        result = probe.measure(model, state)
        result.update(nmax=nmax, height=height, profile=profile, arm=arm,
                      semi_implicit=semi_implicit)
        records.append(result)
        (ROOT / f'pair-{key}.json').write_text(json.dumps(records, indent=2))
        jax.clear_caches()
    print(json.dumps(records), flush=True)
    a, b = records
    assert abs(b['relative_mass_change']) < 1e-13, b
    assert abs(b['relative_energy_change']) <= abs(a['relative_energy_change']) + 1e-13, (a, b)
    if profile != 'moving':
        assert max(b['max_abs_u'], b['max_abs_v']) < 0.1, b


@pytest.mark.parametrize('semi_implicit', [False, True])
def test_flat_bitwise(semi_implicit):
    set_policy(PrecisionPolicy.fp64())
    old_model, old_state = probe.terrain_case(height=0.0, moving=True,
        semi_implicit=semi_implicit, module=baseline_module())
    new_model, new_state = probe.terrain_case(height=0.0, moving=True,
        semi_implicit=semi_implicit)
    old = old_model.step(old_state, 6.0)
    new = new_model.step(new_state, 6.0)
    byte_counts = {}
    for a, b in zip(old, new):
        # Byte comparison includes signed zero, unlike array_equal on floats.
        assert np.asarray(a.data).tobytes() == np.asarray(b.data).tobytes(), a.name
        byte_counts[a.name] = np.asarray(a.data).nbytes
    (ROOT / f'flat-bytes-{int(semi_implicit)}.json').write_text(json.dumps(byte_counts, indent=2))
    wrong = np.array(new.theta_prime_hat.data, copy=True)
    wrong.flat[0] += 1e-8
    assert wrong.tobytes() != np.asarray(old.theta_prime_hat.data).tobytes()


def test_energy_nonregression():
    paths = sorted(ROOT.glob('pair-*.json'))
    assert len(paths) == 24
    for path in paths:
        a, b = json.loads(path.read_text())
        assert a['arm'] == 'baseline' and b['arm'] == 'candidate'
        for key in ['nmax', 'height', 'profile', 'semi_implicit', 'initial_mass', 'initial_energy']:
            assert a[key] == b[key], (key, a, b)
        assert abs(b['relative_mass_change']) < 1e-13, b
        assert abs(b['relative_energy_change']) <= abs(a['relative_energy_change']) + 1e-13, (a, b)


@pytest.mark.parametrize('semi_implicit', [False, True])
def test_gradient_evidence(semi_implicit):
    import contextlib
    set_policy(PrecisionPolicy.fp64())
    with (ROOT / f'gradient-{int(semi_implicit)}.txt').open('w') as stream:
        with contextlib.redirect_stdout(stream):
            probe.test_gradient_through_one_terrain_step(semi_implicit)
