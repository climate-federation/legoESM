"""Issue 2982: read-only cached ERA5 startup through the ICON-NH driver.

Run explicitly with pytest -s on a compute node. The level count is the
unchanged driver GridConfig default (the ICON deck leaves it to the CLI).
No time integration, remap or production config change.
"""
import json
import logging
import subprocess
import tempfile
from pathlib import Path


def test_cached_era5_start():
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.training.era5_to_state import load_era5_ic, era5_icon_inventory
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    source = Path('/scratch/b/b381103/sfno_era5_pool/legacy_1979-01-01.zarr')
    assert source.is_dir(), source
    output_dir = Path(tempfile.mkdtemp(prefix='start-',
        dir='/scratch/b/b381103/issue_logs/campaign_2026-12-24/i2982'))
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type='mpas', resolution=3),
        dycore=DycoreConfig(model_type='nonhydrostatic', discretization='icon',
                            column_lane=True, fix_mass=False, energy_fixer=False),
        ic='era5', ic_path=str(source), start_year=1979, precision='fp64',
        microphysics='kessler', turbulence='icon_tmx', convection='none',
        gravity_wave_drag='none', radiation='gray', topography='flat',
        output=OutputConfig(output_dir=str(output_dir)))
    logging.basicConfig(level=logging.INFO, force=True)
    drv = ModelDriver(cfg, output_dir=Path(cfg.output.output_dir))
    drv.setup()
    model = drv.model
    report = era5_icon_inventory(load_era5_ic(str(source), 1979), model.grid,
                                 model.dyn.metrics, drv.state.native,
                                 model.tracer_names, moist=model.moist)
    from legoesm.training.era5_to_state import open_era5_zarr
    import hashlib
    ds = open_era5_zarr(str(source))
    report['actual_source_time'] = str(ds.time.values[0])
    report['source_dimensions'] = dict(ds.sizes)
    report['pressure_levels_hPa'] = ds.level.values.tolist()
    report['source_metadata_sha256'] = hashlib.sha256((source/'zarr.json').read_bytes()).hexdigest()
    ds.close()
    digest = hashlib.sha256()
    for path in sorted(source.rglob('*')):
        if path.is_file():
            digest.update(str(path.relative_to(source)).encode())
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
    report['source_tree_sha256'] = digest.hexdigest()
    report['git_dirty'] = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    report['tracked_diff_sha256'] = hashlib.sha256(subprocess.check_output(['git', 'diff', 'HEAD'])).hexdigest()
    report['git_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    report['source_path'] = str(source)
    report['requested_time'] = '1979-01-01T00:00:00'
    report['precision'] = cfg.precision
    report['configuration'] = {'resolution': cfg.grid.resolution, 'nlev': cfg.grid.nlev,
                               'topography': cfg.topography, 'microphysics': cfg.microphysics,
                               'turbulence': cfg.turbulence, 'radiation': cfg.radiation}
    print('REAL_ERA5_INVENTORY ' + json.dumps(report, sort_keys=True))
