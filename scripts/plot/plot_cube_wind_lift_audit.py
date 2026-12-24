"""Issue 2976 diagnostic arms; execute only on a compute node.

Run directly, or through node.sbatch using this file as the pytest TESTFILE.
The protocol is committed in docs/atmosphere/issue_2976_wind_lift_audit.md.
No diagnostic arm below is a proposed second production lift.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.core.operators_cdgrid import (
    center_to_dgrid_vector, dgrid_vorticity, dgrid_vorticity_core, interp_center_to_corner,
    interp_corner_to_center, pad_halo_auto,
)
from legoesm.grids.cubed_sphere import (
    create_cubed_sphere, lonlat_to_cartesian, unit_vect_latlon,
    gnomonic_ed_corner_ext_lonlat, normalize_vect,
)
from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
from legoesm.grids.halo import (
    get_corner_fill_mode, get_halo_backend, pad_halo_vector, face_gnomonic_to_lonlat,
)

OUT = Path('/scratch/b/b381103/issue_logs/campaign_2026-12-24')
SPEED = 30.0  # Same equatorial speed as the existing issue regression.
RESOLUTIONS = (24, 48, 96)
ARMS = ('before', 'three_local', 'cartesian_four', 'cartesian_four_corner',
        'cartesian_three_halo', 'cartesian_three', 'exact')


def field(lon, lat, name):
    """Cartesian velocity and exact outward relative curl times radius."""
    x, y, z = lonlat_to_cartesian(lon, lat)
    if name == 'solid_body':
        return SPEED * jnp.stack((-y, x, jnp.zeros_like(x)), -1), 2 * SPEED * z
    if name == 'degree_two':
        return SPEED * jnp.stack((x*y, z*z-x*x, -y*z), -1), -6 * SPEED * x*z
    raise ValueError(name)


def project(velocity, lon, lat, ca, sa):
    east, north = unit_vect_latlon(lon, lat)
    ue = jnp.sum(velocity * east, axis=-1)
    vn = jnp.sum(velocity * north, axis=-1)
    return ca * ue + sa * vn, -sa * ue + ca * vn


def corner_frame(cd):
    """Expose the existing angle builder's geographic frame, including poles.

    The equiangular lattice is exactly cubed_sphere_cdgrid.py:816-821;
    the existing public map and Cartesian-vector helpers do the geometry.
    """
    n = cd.base.n
    if cd.base.gnomonic_form == 'ed':
        lon, lat = gnomonic_ed_corner_ext_lonlat(n)
    else:
        delta = jnp.pi / (2*n)
        a = jnp.linspace(-jnp.pi/4-delta, jnp.pi/4+delta, n+3)
        ai, aj = jnp.meshgrid(a, a, indexing='ij')
        faces = [face_gnomonic_to_lonlat(f, ai, aj) for f in range(6)]
        lon, lat = (jnp.stack([p[k] for p in faces]) for k in (0, 1))
    xyz = jnp.stack(lonlat_to_cartesian(lon, lat), -1)
    centre = xyz[:, 1:-1, 1:-1]
    tangent = xyz[:, 2:, 1:-1]-xyz[:, :-2, 1:-1]
    tangent = normalize_vect(tangent-jnp.sum(tangent*centre, axis=-1)[..., None]*centre)
    return lon[:, 1:-1, 1:-1], lat[:, 1:-1, 1:-1], tangent


def unproject(u, v, cd, frame):
    ca, sa = cd.cos_angle_corner, cd.sin_angle_corner
    east, north = unit_vect_latlon(*frame[:2])
    return ((ca*u-sa*v)[..., None]*east
            + (sa*u+ca*v)[..., None]*north)


def variants(velocity, cd, frame):
    """Interventions reuse the existing interpolation and halo operators."""
    g = cd.base
    uv = project(velocity, g.lon, g.lat, g.cos_angle, g.sin_angle)
    before = center_to_dgrid_vector(*uv, cd)
    pads = pad_halo_vector(*uv, g.cos_angle, g.sin_angle,
                           g.cos_angle_padded, g.sin_angle_padded,
                           interp_offsets=g.halo_interp_offsets)
    local = [a for a in before]
    cart3 = [a for a in before]
    cart3_halo = [a for a in before]
    cart4_corner = [a for a in before]
    cart_pad = pad_halo_auto(velocity, cd)
    cart4 = project(interp_center_to_corner(velocity, cd, padded=cart_pad), *frame[:2],
                    cd.cos_angle_corner, cd.sin_angle_corner)
    positions = np.stack(lonlat_to_cartesian(g.lon, g.lat), -1).reshape(-1, 3)
    corner_positions = np.stack(lonlat_to_cartesian(cd.lon_corner, cd.lat_corner), -1)
    for i, pi, si in ((0, 0, 1), (-1, -1, -2)):
        for j, pj, sj in ((0, 0, 1), (-1, -1, -2)):
            for component, padded in enumerate(pads):
                value = (padded[:, si, sj] + padded[:, pi, sj]
                         + padded[:, si, pj]) / 3
                local[component] = local[component].at[:, i, j].set(value)
                cart4_corner[component] = cart4_corner[component].at[:, i, j].set(cart4[component][:, i, j])
            halo_mean = (cart_pad[:, si, sj] + cart_pad[:, pi, sj]
                         + cart_pad[:, si, pj]) / 3
            halo_values = project(halo_mean, frame[0][:, i, j], frame[1][:, i, j],
                                  cd.cos_angle_corner[:, i, j], cd.sin_angle_corner[:, i, j])
            for component, value in enumerate(halo_values):
                cart3_halo[component] = cart3_halo[component].at[:, i, j].set(value)
            # Three actual cells meeting the geometric vertex; no diagonal
            # halo sample and no local/geographic-component averaging.
            distance = np.sum((corner_positions[:, i, j, None, :]
                               - positions[None, :, :])**2, axis=-1)
            nearest = np.argsort(distance, axis=-1, kind='stable')[:, :3]
            assert all(len(set(ids // (g.n*g.n))) == 3 for ids in nearest)
            mean = jnp.mean(velocity.reshape(-1, 3)[nearest], axis=1)
            values = project(mean, frame[0][:, i, j], frame[1][:, i, j],
                             cd.cos_angle_corner[:, i, j], cd.sin_angle_corner[:, i, j])
            for component, value in enumerate(values):
                cart3[component] = cart3[component].at[:, i, j].set(value)
    return uv, dict(before=before, three_local=tuple(local),
                    cartesian_four=cart4, cartesian_three=tuple(cart3),
                    cartesian_four_corner=tuple(cart4_corner),
                    cartesian_three_halo=tuple(cart3_halo))


def scores(error, area):
    corner = np.zeros_like(error, dtype=bool)
    corner[:, (0, 0, -1, -1), (0, -1, 0, -1)] = True
    interior = np.zeros_like(corner)
    interior[:, 1:-1, 1:-1] = True
    result = {}
    for name, mask in (('area', np.ones_like(corner)), ('corner', corner),
                       ('interior', interior)):
        result[name] = float(np.sqrt(np.sum(area[mask]*error[mask]**2)
                                     / np.sum(area[mask])))
        result[name+'_max'] = float(np.max(np.abs(error[mask])))
    return result


def budgets(velocity, position, area, radius):
    return dict(ke=float(jnp.sum(area*jnp.sum(velocity**2, axis=-1)/2)),
                radial_ke=float(jnp.sum(area*jnp.sum(velocity*position, axis=-1)**2/2)),
                angular_momentum=np.asarray(radius*jnp.sum(
                    area[..., None]*jnp.cross(position, velocity), axis=(0, 1, 2))).tolist())


def must_reject(check, value):
    try:
        check(value)
    except AssertionError:
        return
    raise AssertionError('Instrument accepted its planted violation')


def spherical_control_gate(errors):
    orders = np.log2(np.asarray(errors[:-1])/np.asarray(errors[1:]))
    assert np.all((orders > 1) & (orders < 3)), (errors, orders)


def run(gnomonic):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('This instrument must run inside SLURM on a compute node')
    set_policy(PrecisionPolicy.fp64())
    if not jax.config.jax_enable_x64:
        raise RuntimeError('JAX_ENABLE_X64=1 required in addition to the precision policy')
    if get_corner_fill_mode() != 'avg' or get_halo_backend() != 'local':
        raise RuntimeError('Protocol requires avg corner fill and local six-face halo')
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    source = root / 'packages/core/legoesm/core/operators_cdgrid.py'
    record = dict(sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root).decode().strip(),
                  operator_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  job=os.environ['SLURM_JOB_ID'], precision='PrecisionPolicy.fp64',
                  grid=gnomonic, corner_fill=get_corner_fill_mode(),
                  halo=get_halo_backend(), jax=jax.__version__, rows=[])
    maps = {}
    # Independent circulation answer: on a unit Cartesian cell, v=x, u=0
    # has unit outward curl. All operands and the result are binary exact.
    zeros = jnp.zeros((6, 2, 2), dtype=jnp.float64)
    ramp = jnp.broadcast_to(jnp.array([[0., 0.], [1., 1.]]), zeros.shape)
    unit_curl = np.asarray(dgrid_vorticity_core(
        zeros, ramp, zeros, jnp.ones((6, 1, 2)),
        jnp.ones((6, 2, 1)), jnp.ones((6, 1, 1))))
    def normalized(value):
        np.testing.assert_array_equal(value, np.ones((6, 1, 1)))
    normalized(unit_curl)
    must_reject(normalized, unit_curl/2)
    must_reject(normalized, -unit_curl)
    record['unit_circulation_control'] = 'unit curl passes; half amplitude and reversed sign rejected'
    exact_history = {name: [] for name in ('solid_body', 'degree_two')}
    original_history = {name: [] for name in exact_history}
    for n in RESOLUTIONS:
        g = create_cubed_sphere(n, dtype=jnp.float64, gnomonic=gnomonic)
        cd = create_cubed_sphere_cdgrid(g, metric_dtype=jnp.float64)
        frame = corner_frame(cd)
        unit = jnp.ones_like(cd.lon_corner)
        zero = jnp.zeros_like(unit)
        paired = unproject(unit, zero, cd, frame)
        stored = unproject(unit, zero, cd, (cd.lon_corner, cd.lat_corner))
        maps[f'frame_mismatch_{n}'] = np.linalg.norm(np.asarray(paired-stored), axis=-1)
        record.setdefault('frames', []).append(dict(
            n=n, max_basis_mismatch=float(np.max(maps[f'frame_mismatch_{n}'])),
            max_tangent_residual=float(jnp.max(jnp.abs(paired-frame[2]))),
            max_position_residual=float(jnp.max(jnp.abs(
                jnp.stack(lonlat_to_cartesian(*frame[:2]), -1)
                - jnp.stack(lonlat_to_cartesian(cd.lon_corner, cd.lat_corner), -1))))))
        for value in (g.lon, g.lat, g.area, g.cos_angle, cd.cosa_corner,
                      cd.lon_corner, cd.dx_edge_y, cd.dy_edge_x):
            assert value.dtype == jnp.float64, value.dtype
        position = jnp.stack(lonlat_to_cartesian(g.lon, g.lat), -1)
        for name in exact_history:
            velocity, curl_r = field(g.lon, g.lat, name)
            corner_velocity, _ = field(cd.lon_corner, cd.lat_corner, name)
            original_exact = project(corner_velocity, cd.lon_corner, cd.lat_corner,
                                     cd.cos_angle_corner, cd.sin_angle_corner)
            exact = project(corner_velocity, *frame[:2],
                            cd.cos_angle_corner, cd.sin_angle_corner)
            expected = np.asarray(curl_r / g.radius)
            actual = np.asarray(dgrid_vorticity(*exact, cd))
            # Known-answer control before attributing any lift errors.
            def orientation(value):
                assert float(np.sum(np.asarray(g.area)*value*expected)) > 0
            orientation(actual)
            must_reject(orientation, -actual)
            correlation = float(np.sum(np.asarray(g.area)*actual*expected))
            negative_control = float(np.sum(np.asarray(g.area)*(-actual)*expected))
            assert negative_control < 0  # the planted sign fault fails >0
            exact_history[name].append(scores(actual-expected, np.asarray(g.area))['area'])
            original_history[name].append(scores(
                np.asarray(dgrid_vorticity(*original_exact, cd))-expected, np.asarray(g.area))['area'])
            uv, arms = variants(velocity, cd, frame)
            arms['exact'] = exact
            source_budget = budgets(velocity, position, g.area, g.radius)
            for arm, winds in arms.items():
                assert winds[0].dtype == jnp.float64
                error = np.asarray(dgrid_vorticity(*winds, cd))-expected
                view = interp_corner_to_center(unproject(*winds, cd, frame))
                row = dict(n=n, field=name, arm=arm,
                           scores=scores(error, np.asarray(g.area)),
                           budget=budgets(view, position, g.area, g.radius),
                           source_budget=source_budget,
                           max_wind_change=float(max(np.max(np.abs(np.asarray(a-b)))
                                                     for a, b in zip(winds, arms['before']))))
                row['interior_max_wind_change'] = float(max(
                    np.max(np.abs(np.asarray(a-b)[:, 1:-1, 1:-1]))
                    for a, b in zip(winds, arms['before'])))
                if arm in ('cartesian_three', 'three_local', 'cartesian_four_corner', 'cartesian_three_halo'):
                    mask = np.ones(winds[0].shape, dtype=bool)
                    mask[:, (0, 0, -1, -1), (0, -1, 0, -1)] = False
                    for a, b in zip(winds, arms['before']):
                        assert np.array_equal(np.asarray(a)[mask], np.asarray(b)[mask])
                record['rows'].append(row)
                maps[f'{name}_{n}_{arm}'] = error
            def energy(amplitude):
                winds = center_to_dgrid_vector(amplitude*uv[0], amplitude*uv[1], cd)
                view = interp_corner_to_center(unproject(*winds, cd, frame))
                return jnp.sum(g.area*jnp.sum(view**2, axis=-1)/2)
            derivative, value = float(jax.grad(energy)(1.0)), float(energy(1.0))
            baseline_row = next(row for row in record['rows']
                                if row['n'] == n and row['field'] == name and row['arm'] == 'before')
            baseline_row['baseline_gradient_relative_residual'] = (derivative-2*value)/(2*value)
            record['rows'][-1]['sign_control'] = [correlation, negative_control]
            record['rows'][-1]['exact_control_amplitude_ratio'] = correlation / float(
                np.sum(np.asarray(g.area)*expected**2))
        jax.clear_caches()
    for name, errors in exact_history.items():
        spherical_control_gate(errors)
    record['original_frame_control_errors'] = original_history
    record['coherent_frame_control_errors'] = exact_history
    if gnomonic == 'equiangular':
        must_reject(spherical_control_gate, original_history['degree_two'])
        record['original_frame_control_rejected'] = True
    record['instrument_validated'] = True
    for row in record['rows']:
        assert np.isfinite(list(row['scores'].values())).all()
    stem = 'issue2976' if gnomonic == 'equiangular' else 'issue2976_ed'
    (OUT / (stem+'_results.json')).write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    np.savez(OUT / (stem+'_maps.npz'), **maps)


def plot(datasets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Seven Okabe-Ito colours; the same arm has the same colour on both grids.
    colors = dict(zip(ARMS, ('#000000', '#E69F00', '#56B4E9', '#0072B2',
                            '#D55E00', '#009E73', '#CC79A7')))
    fig, axes = plt.subplots(4, 4, figsize=(18, 16), constrained_layout=True)
    panels = [(record, maps, name) for record, maps in datasets
              for name in ('solid_body', 'degree_two')]
    fig.suptitle('Standalone wind-lift diagnostics; no production fix\n'
                 + 'Data '+datasets[0][0]['sha'][:12]+'; job '+datasets[0][0]['job']
                 + '; PrecisionPolicy.fp64', fontsize=13)
    for r, (record, maps, name) in enumerate(panels):
        rows = [row for row in record['rows'] if row['field'] == name]
        for arm in ARMS:
            selected = [row for row in rows if row['arm'] == arm]
            axes[r, 0].loglog(RESOLUTIONS, [row['scores']['corner'] for row in selected],
                              'o-', color=colors[arm], label=arm)
            axes[r, 1].loglog(RESOLUTIONS, [row['scores']['area'] for row in selected],
                              'o-', color=colors[arm], label=arm)
        label = record['grid']+' '+name
        axes[r, 0].set(title=label+' corner RMS', ylabel='curl error [s⁻¹]', xlabel='C resolution')
        axes[r, 1].set(title=label+' global area RMS', xlabel='C resolution')
        axes[r, 0].legend(fontsize=7)
        # Polar face, southwest 8x8 cells: same signed scale before/after.
        before = maps[f'{name}_96_before'][4, :8, :8]
        after = maps[f'{name}_96_cartesian_three'][4, :8, :8]
        bound = max(float(np.max(np.abs(before))), float(np.max(np.abs(after))))
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('okabe_ito_diverging', ['#0072B2', '#FFFFFF', '#D55E00'])
        for c, data, title in ((2, before, 'before'), (3, after, 'physical-three (unshipped)')):
            im = axes[r, c].imshow(data.T, origin='lower', cmap=cmap, vmin=-bound, vmax=bound)
            axes[r, c].set(title='C96 face 4 corner: '+title, xlabel='i cell', ylabel='j cell')
            fig.colorbar(im, ax=axes[r, c], label='signed curl error [s⁻¹]')
    fig.savefig(OUT / 'issue2976_wind_lift.png', dpi=160)
    plt.close(fig)


def test_cube_wind_lift_audit():
    """Compute-node entry for the campaign's existing pytest launcher."""
    for form in ('equiangular', 'ed'):
        run(form)


def test_plot_cube_wind_lift_artifact():
    """Render existing committed-probe results without repeating numerics."""
    datasets = []
    for stem in ('issue2976', 'issue2976_ed'):
        record = json.loads((OUT/(stem+'_results.json')).read_text())
        assert record['instrument_validated']
        with np.load(OUT/(stem+'_maps.npz')) as arrays:
            maps = {key: arrays[key] for key in arrays.files}
        datasets.append((record, maps))
    assert datasets[0][0]['sha'] == datasets[1][0]['sha']
    assert datasets[0][0]['job'] == datasets[1][0]['job']
    plot(datasets)
    assert (OUT/'issue2976_wind_lift.png').stat().st_size > 0


if __name__ == '__main__':
    test_cube_wind_lift_audit()
    test_plot_cube_wind_lift_artifact()
