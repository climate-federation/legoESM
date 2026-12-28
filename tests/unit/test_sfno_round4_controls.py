"""CPU launch-gate controls, with nonzero planted violations."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from scripts.data import generate_fv3_duo_era5_pairs as gen
from scripts.validate import sfno_round4_controls as controls
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy


def test_manifest_schedule_is_exact_shardable_and_content_pinned(tmp_path):
    rows = [dict(start=t, split='train', shift_k=0) for t in
            ('1940-01-04T00', '1940-01-06T01', '1940-01-09T02')]
    rows.append({**rows[1], 'shift_k': 2})
    path = tmp_path / 'dates.json'
    path.write_text(json.dumps(dict(rows=rows)))
    a, pin = gen.manifest_times(path, 0)
    shifted, _ = gen.manifest_times(path, 2)
    assert np.array_equal(a.astype(str), [r['start'] for r in rows[:3]])
    assert shifted.tolist() == a[1:2].tolist()
    assert np.array_equal(np.sort(np.concatenate([a[i::2] for i in range(2)])), a)
    # A byte change changes the identity even when selected timestamps agree.
    path.write_text(path.read_text() + '\n')
    assert gen.manifest_times(path, 0)[1] != pin
    args = SimpleNamespace(continue_from=None, date_manifest=path, first=None, last=None,
                           gap_hours=None, years=None, delta_t_k=0)
    assert gen.select_times(args)[1]['date_manifest_sha256'] != pin
    args.first = '1940-01-01T00'
    with pytest.raises(ValueError, match='combined'):
        gen.select_times(args)
    for defect in ('duplicate', 'split', 'orphan', 'subhour'):
        bad = deepcopy(rows)
        if defect == 'duplicate':
            bad.append(bad[0])
        elif defect == 'split':
            bad[0]['start'] = '1958-06-01T00'
        elif defect == 'orphan':
            bad[-1]['start'] = '1940-02-01T00'
        else:
            bad[0]['start'] += ':30'
        path.write_text(json.dumps(dict(rows=bad)))
        with pytest.raises(ValueError):
            gen.manifest_times(path, 0)


def test_shifted_clearance_checks_all_heldout_and_forward_windows():
    rows = [dict(start='1957-12-20T00', split='train', shift_k=s) for s in (0, 2)]
    rows.append(dict(start='1958-01-05T00', split='validation', shift_k=0))
    result = controls.shifted_clearance(rows)
    assert result[0]['start_gap_h'] == 384 and result[0]['window_clearance_h'] == 381
    # This additional held-out date is closer; an endpoints-only check misses it.
    rows.append(dict(start='1958-01-01T00', split='validation', shift_k=-4))
    assert controls.shifted_clearance(rows)[0]['start_gap_h'] == 288
    bad = deepcopy(rows)
    bad[0]['start'] = bad[1]['start'] = '1957-12-25T00'
    with pytest.raises(ValueError, match='clearance'):
        controls.shifted_clearance(bad)
    bad = deepcopy(rows)
    bad[1]['split'] = 'validation'
    with pytest.raises(ValueError):
        controls.shifted_clearance(bad)


def test_generator_refuses_changed_manifest_or_unstamped_policy_before_ingestion(tmp_path, monkeypatch):
    import importlib
    provenance = importlib.import_module('legoesm.io.git_provenance')
    monkeypatch.setattr(provenance, 'git_provenance', lambda *a: SimpleNamespace(dirty=True, commit='test'))
    manifest = tmp_path / 'dates.json'
    manifest.write_text(json.dumps(dict(rows=[dict(start='1940-01-04T00', split='train', shift_k=0)])))
    out = tmp_path / 'outputs'
    argv = ['--date-manifest', str(manifest), '--out-dir', str(out), '--eta', 'fv3_l64_gfs',
            '--resolution', '192', '--km', '64', '--k-split', '1', '--n-split', '8',
            '--terrain-filter-iter', '4', '--shard', '0', '--n-shards', '1',
            '--dt', '150', '--d-con', '1', '--d-con-nh-closure', 'energy',
            '--hours', '3', '--delta-t-k', '0', '--plevs-hpa', '500']
    with pytest.raises(SystemExit) as missing:   # no silent energy-fixer choice
        gen.main(argv)
    assert missing.value.code == 2 and not out.exists()
    argv += ['--consv-te', '1', '--consv-te-adiabatic', '--consv-te-include-lid',
             '--w-limiter-heat-return']
    # The planted dirty-provenance exit occurs after atomic settings publication,
    # but before any ERA5 extraction/model construction/integration.
    with pytest.raises(SystemExit, match='clean checkout'):
        gen.main(argv)
    settings = json.loads((out / 'settings.json').read_text())
    assert settings['precision_policy'] == 'fp64' and settings['native_storage_dtype'] == 'float32'
    assert settings['manifest_starts'] == ['1940-01-04T00']
    assert settings['consv_te'] == 1.0 and settings['consv_te_adiabatic'] is True
    assert settings['consv_te_include_lid'] is True and settings['w_limiter_heat_return'] is True
    original_manifest = manifest.read_text()
    manifest.write_text(original_manifest + '\n')
    with pytest.raises(SystemExit, match='other settings'):
        gen.main(argv)
    # A legacy directory without the resolved precision identity also refuses.
    manifest.write_text(original_manifest)  # isolate policy; manifest identity agrees again
    settings.pop('precision_policy')
    (out / 'settings.json').write_text(json.dumps(settings, sort_keys=True))
    with pytest.raises(SystemExit, match='other settings'):
        gen.main(argv)


def test_storage_counts_nonempty_file_bytes_and_refuses_links(tmp_path):
    (tmp_path / 'a').write_bytes(b'x' * 123)
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub/b').write_bytes(b'y' * 456)
    got = controls.storage_bytes(tmp_path)
    assert got['logical_bytes'] == 579 and got['files'] == 2
    (tmp_path / 'link').symlink_to(tmp_path / 'a')
    with pytest.raises(ValueError, match='symlink'):
        controls.storage_bytes(tmp_path)
    directory_link = tmp_path / 'dirlink'
    directory_link.symlink_to(tmp_path / 'sub', target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        controls.storage_bytes(directory_link)


def test_opposite_withheld_heat_cannot_hide_local_debt():
    result = controls.heat_closure(10.0, 10.0, 0.0, withheld_abs_j=2.0)
    assert result['application_closed'] and result['withheld_debt']
    with pytest.raises(ValueError, match='magnitude'):
        controls.heat_closure(10.0, 9.0, 1.0, withheld_abs_j=0.0)


def test_invariant_control_rejects_bad_code_empty_missing_and_changed_content(tmp_path, monkeypatch):
    target = tmp_path / 'target'
    target.write_bytes(b'nonempty synthetic GRIB fixture')
    link = tmp_path / 'link'
    link.symlink_to(target)
    def command(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout='129\n' if 'showcode' in cmd else '123.0\n', stderr='')
    monkeypatch.setattr(controls.subprocess, 'run', command)
    assert controls.invariant_receipt(link)['bytes'] == target.stat().st_size
    monkeypatch.setattr(controls.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='130\n', stderr=''))
    with pytest.raises(ValueError, match='parameter'):
        controls.invariant_receipt(link)
    def mutate_during_read(cmd, **kwargs):
        if 'showcode' in cmd:
            return SimpleNamespace(returncode=0, stdout='129\n', stderr='')
        target.write_bytes(b'planted source replacement during CDO read')
        return SimpleNamespace(returncode=0, stdout='123.0\n', stderr='')
    monkeypatch.setattr(controls.subprocess, 'run', mutate_during_read)
    with pytest.raises(ValueError, match='changed'):
        controls.invariant_receipt(link)
    target.write_bytes(b'')
    with pytest.raises(ValueError, match='empty'):
        controls.invariant_receipt(link)
    target.unlink()
    with pytest.raises(FileNotFoundError):
        controls.invariant_receipt(link)


def test_native_cpu_budget_observes_heat_mass_and_aam_without_changing_state(monkeypatch):
    """One actual damped native step: audited and default outputs agree exactly."""
    from tests.atmosphere.nonhydrostatic.unit.test_fv3_duo_era5_nh_ic import _build, DT
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.core import fv3_acoustic_3d as acoustic
    old_policy = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        dyn, ic = _build(u_solid=80.0, d_con=1.0, d_con_nh_closure='energy')
        diag = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(pre_remap_diag=True))
        view = gen.probe.make_view(diag, stack_held_suarez_metrics(diag.grid.ctx_np)[0])
        receipt = controls.precision_receipt(diag, ic)
        set_policy(PrecisionPolicy.fp32())
        with pytest.raises(ValueError, match='fp64'):
            controls.precision_receipt(diag, ic)
        set_policy(PrecisionPolicy.fp64())
        baseline = dyn.step(ic, DT)
        out = diag.step(ic, DT)
        for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(baseline), strict=True):
            np.testing.assert_array_equal(a, b)
        before, after = [gen.probe.budgets(diag, b, view) for b in (ic, out)]
        report = controls.native_step_budget(diag, out, view, before, after, 1, DT)
        assert report['heat']['requested_j'] > 0
        assert report['heat']['returned_j'] > 0
        assert report['heat']['application_closed'], report['heat']
        assert not report['conservation_pass'] and report['physical_aam_residual'] is None
        disabled = controls.heat_closure(report['heat']['requested_j'], 0.0, report['heat']['withheld_j'])
        assert not disabled['application_closed'] and disabled['relative_residual'] > 1e-10
        # Observe nonzero mass and AAM perturbations through the same full-state instrument.
        mass_bad = {**out, 'state': {**out['state'], 'delp': out['state']['delp'] * 1.001}}
        aam_bad = {**out, 'state': {**out['state'], 'u': out['state']['u'] + 10.0}}
        mass_change = gen.probe.budgets(diag, mass_bad, view)['dry_mass'] - after['dry_mass']
        aam_change = gen.probe.budgets(diag, aam_bad, view)['aam'] - after['aam']
        assert mass_change > 0 and aam_change != 0
        # Real disabled heat application: keep the kernel's requested heat/cut,
        # return the unheated state, and require the audit to catch the loss.
        real = acoustic.apply_dissipative_heating_3d
        def no_return(ctx, state, *args, **kwargs):
            result = real(ctx, state, *args, **kwargs)
            if not kwargs.get('hydrostatic', True):
                return state, result[1], result[2]
            return result
        monkeypatch.setattr(acoustic, 'apply_dissipative_heating_3d', no_return)
        broken = FV3DuoDynamicsModel(dyn.grid, diag.config)
        bout = broken.step(ic, DT)
        bafter = gen.probe.budgets(broken, bout, view)
        broken_report = controls.native_step_budget(broken, bout, view, before, bafter, 1, DT)
        assert not broken_report['heat']['application_closed'], broken_report
        # Tiny-generator integration retains audit and fp32 stored fields.
        ds, attrs = gen.make_sample(diag, view, ic, DT, 1, [5e4], native_budget_audit=True)
        assert attrs['native_budget_audit'][0]['heat']['application_closed']
        assert ds['state_pt'].dtype == np.float32
        root = os.environ.get('SFNO_R4_ROOT')
        if root:
            controls.write_json(Path(root) / 'native_control.json', dict(
                precision=receipt, heat=report['heat'], disabled_return=broken_report['heat'],
                native_step=report, planted_mass_change_kg=mass_change,
                planted_aam_change_kg_m2_s=aam_change,
                state_parity='all native leaves exactly equal; synthetic C12 L5 CPU one-step'))
    finally:
        set_policy(old_policy)
