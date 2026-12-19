"""Planted controls for issue 2762 whole-step attribution."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'bench'))
from profile_matrix_step import attribute_trace, dot_family, dot_inventory, errors  # noqa: E402


def test_union_share_excludes_wrappers_and_nondot():
    events = [dict(ph='X', name='i2762_step', ts=0, dur=100),
              dict(ph='X', name='wrapper', ts=0, dur=100),
              dict(ph='X', name='a', ts=10, dur=30, args={'hlo_op': 'dot.1'}),
              dict(ph='X', name='b', ts=20, dur=30, args={'hlo_op': 'dot.2'}),
              dict(ph='X', name='fft', ts=50, dur=40, args={'hlo_op': 'fft.1'})]
    inventory = {'dot.1': 'grids/gaussian.py', 'dot.2': 'ml/spectral_conv.py'}
    row = attribute_trace(events, inventory, 1)
    assert row['dot_share'] == .4  # union [10,50], not summed 60/100
    assert row['infinite_dot_speedup_ceiling'] == pytest.approx(5 / 3)
    assert row['family_ms']['Legendre'] == .03
    assert row['family_ms']['SFNO spectral mixing'] == .03
    with pytest.raises(ValueError, match='missing from trace'):
        attribute_trace(events[:2], inventory, 1)
    with pytest.raises(ValueError, match='unmapped dot'):
        attribute_trace(events, {'dot.1': 'grids/gaussian.py'}, 1)
    with pytest.raises(ValueError, match='step windows'):
        attribute_trace(events, inventory, 2)
    with pytest.raises(ValueError, match='missing from trace window'):
        attribute_trace(events + [dict(ph='X', name='i2762_step', ts=200, dur=100)],
                        inventory, 2)


def test_inventory_keeps_shapes_and_no_fusion_proxy():
    hlo = ('  %dot.1 = f64[2,3] dot(%a, %b), metadata={source_file="grids/gaussian.py"}\n'
           '  %multiply.1 = f64[2,3] multiply(%a,%b)\n')
    assert list(dot_inventory(hlo)) == ['dot.1']
    assert 'f64[2,3]' in dot_inventory(hlo)['dot.1']
    assert 'dot.1' in dot_inventory(hlo.replace('%dot.1', 'ROOT %dot.1'))
    assert dot_family('grids/gaussian.py source_line=1710') == 'wind inverse'


def test_accuracy_detects_nonzero_perturbation():
    import numpy as np
    row = errors(np.array([3., 4.]), np.array([3., 5.]))[0]
    assert row['max_abs'] == 1
    assert row['relative_l2'] == .2
    assert row['finite']


def test_real_driver_smoke(tmp_path, monkeypatch):
    """Exercise tracing, compilation, timing, attribution and JVP end to end."""
    import json
    import jax
    import jax.numpy as jnp
    from profile_matrix_step import main
    original_jvp = jax.jvp
    def corrupt_joint_primal(*args, **kwargs):
        primal, tangent = original_jvp(*args, **kwargs)
        return jax.tree.map(jnp.zeros_like, primal), tangent
    monkeypatch.setattr(jax, 'jvp', corrupt_joint_primal)
    assert main(['--out', str(tmp_path), '--truncation', '8', '--levels', '3',
                 '--embed', '12', '--blocks', '2', '--repeats', '2',
                 '--trace-repeats', '2']) == 0
    data = json.loads((tmp_path / 'profile.json').read_text())
    assert len(data['rows']) == 4
    for row in data['rows']:
        assert len(row['clean_ms']) == 2
        assert 'unmeasured' not in row['attribution'], row['attribution']
        assert 0 <= row['attribution']['dot_share'] < 1
    for kind in data['accuracy'].values():
        assert any(leaf['reference_l2'] > 0 for leaf in kind['output'])
        for quantity in kind.values():
            assert all(leaf['finite'] for leaf in quantity)


def test_plot_receipt(tmp_path, monkeypatch):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location(
        'plot_matrix_step', Path(__file__).resolve().parents[2]
        / 'scripts' / 'plot' / 'plot_matrix_step.py')
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    from matplotlib.axes import Axes
    original_bar = Axes.bar
    heights = []
    def record_bar(self, x, height, *args, **kwargs):
        heights.append(list(height))
        return original_bar(self, x, height, *args, **kwargs)
    monkeypatch.setattr(Axes, 'bar', record_bar)
    rows = [dict(kind=kind, gemm=mode, median_ms=2, min_ms=1, max_ms=3,
                 clean_ms=[1, 3], attribution={'dot_share': .25})
            for kind in ('spectral_pe', 'sfno_pe') for mode in ('0', '1')]
    receipt = tmp_path / 'receipt.json'
    accuracy = {kind: {quantity: [dict(finite=True, relative_l2=error, max_abs=error)]
                       for quantity, error in zip(('output', 'jvp'), values)}
                for kind, values in [('spectral_pe', [1e-12, 1e-11]),
                                     ('sfno_pe', [1e-9, 1e-8])]}
    receipt.write_text(json.dumps(dict(grid={'T': 8, 'levels': 3}, rows=rows,
                                      accuracy=accuracy,
                                      net_config={'embed_dim': 12, 'n_blocks': 2},
                                      started_utc='2026-12-18T00:00:00+00:00',
                                      finished_utc='2026-12-18T00:01:00+00:00')))
    image = tmp_path / 'plot.png'
    assert plot.main([str(receipt), str(image)]) == 0
    assert image.stat().st_size > 1000
    assert heights[2] == [1e-12, 1e-11, 1e-9, 1e-8]
