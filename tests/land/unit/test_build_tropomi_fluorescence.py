"""TROPOMI's daily files -> monthly means on the grid and around towers."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts/data'))         # by name, as its workers need it
import build_tropomi_fluorescence as B  # noqa: E402

LAT, LON = np.array([67.5, 22.5, -22.5, -67.5]), np.arange(-157.5, 180., 45.)          # from north to south, like the satellite file


def write_day(path, lat, lon, value, cloud):
    import netCDF4
    with netCDF4.Dataset(path, 'w') as ds:
        ds.createDimension('n_elem', len(lat))
        for name, v in (('PRODUCT/latitude', lat), ('PRODUCT/longitude', lon), ('PRODUCT/SIF_Corr_743', value),
                        ('PRODUCT/SIF_743', 9. + 0 * value), ('PRODUCT/SUPPORT_DATA/INPUT_DATA/cloud_fraction_L2', cloud)):
            ds.createVariable(name, 'f4', ('n_elem',), fill_value=-999.)[:] = np.ma.masked_invalid(v)


def test_means_of_a_month_equal_a_count_by_hand(tmp_path):
    r, towers = np.random.default_rng(0), np.array([[10.1, 20.], [10.1, 179.98], [-35., -179.95]])
    seen = []
    for day in ('2019-06-30', '2019-07-01', '2019-07-02'):
        lat, lon = r.uniform(-89.9, 89.9, 400), r.uniform(-180., 180., 400)
        for k, (north, east) in enumerate(towers):                                       # a crowd around every tower, also beyond the date line
            lat[k * 60:k * 60 + 60] = north + r.uniform(-.2, .2, 60)
            lon[k * 60:k * 60 + 60] = (east + r.uniform(-.2, .2, 60) + 180) % 360 - 180
        value, cloud = r.normal(.2, .5, 400), r.uniform(0, .8, 400)
        value[::50] = np.nan
        write_day(tmp_path / f'{day}.nc', lat, lon, value, cloud)
        seen += [(day[:7], *(np.float32(v) for v in one)) for one in zip(lat, lon, value, cloud)]
    xr.Dataset(coords=dict(lat=LAT, lon=LON)).to_netcdf(tmp_path / 'like.nc')
    (tmp_path / 'towers.csv').write_text('lat,lon\n' + ''.join(f'{a},{b}\n' for a, b in towers))
    B.main(['grid', '--folder', str(tmp_path), '--like', str(tmp_path / 'like.nc'), '--towers', str(tmp_path / 'towers.csv'),
            '--out', str(tmp_path / 'out/tropomi.nc'), '--workers', '2'])
    good = [s for s in seen if np.isfinite(s[3]) and s[4] < B.MOST_CLOUD]
    assert 300 < len(good) < 900 and min(s[3] for s in good) < 0                          # noise below zero stays
    with xr.open_dataset(tmp_path / 'out/tropomi.nc') as got:
        assert [str(t)[:7] for t in got.time.values] == ['2019-06', '2019-07'] and got.days.values.tolist() == [1, 2]
        for t, month in enumerate(('2019-06', '2019-07')):
            for i, north in enumerate(LAT):
                for j, east in enumerate(LON):
                    inside = [s[3] for s in good if s[0] == month and abs(s[1] - north) < 22.5 and abs(s[2] - east) < 22.5]
                    assert got.soundings.values[t, i, j] == len(inside)
                    np.testing.assert_allclose(got.fluorescence.values[t, i, j], np.mean(inside) if inside else np.nan, rtol=1e-5, atol=1e-6)
            for k, (north, east) in enumerate(towers):
                km = lambda s: 111.2 * np.hypot(s[1] - north, ((s[2] - east + 180) % 360 - 180) * np.cos(np.deg2rad(north)))
                inside = [s[3] for s in good if s[0] == month and km(s) < 12]
                assert got.tower_soundings.values[t, k] == len(inside) > 5
                np.testing.assert_allclose(got.tower_fluorescence.values[t, k], np.mean(inside), rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(np.stack([got.tower_lat, got.tower_lon], 1), towers)
    with pytest.raises(FileExistsError):
        B.grid(tmp_path, tmp_path / 'like.nc', tmp_path / 'towers.csv', tmp_path / 'out/tropomi.nc', 1)
    xr.Dataset(coords=dict(lat=LAT, lon=LON[:4])).to_netcdf(tmp_path / 'half.nc')
    with pytest.raises(ValueError, match='around the globe'):
        B.grid(tmp_path, tmp_path / 'half.nc', tmp_path / 'towers.csv', tmp_path / 'other.nc', 1)


def test_fetch_takes_every_day_once_and_whole(tmp_path, monkeypatch):
    """A file starts some minutes after midnight or before it; both belong to the day that they cover."""
    days = [f'2021-02-{d:02d}' for d in range(1, 29)]
    begin = [f'{d}T00:19:00+00:00' for d in days]
    begin[4] = '2021-02-04T23:58:00+00:00'
    content, asked = {d: bytes([k]) * (100 + k) for k, d in enumerate(days)}, []
    portal = dict(features=[dict(properties=dict(start_datetime=b), assets=dict(product={'href': f'https://portal/{d}', 'file:size': len(content[d])}))
                            for b, d in zip(begin, days)])

    def answer(address, timeout):
        asked.append(address)
        return io.BytesIO(json.dumps(portal).encode() if 'search' in address else content[address.rsplit('/', 1)[1]])
    monkeypatch.setattr(B.urllib.request, 'urlopen', answer)
    B.main(['fetch', '--first', '2021-02', '--last', '2021-02', '--folder', str(tmp_path / 'new')])
    assert {p.stem: p.read_bytes() for p in (tmp_path / 'new').iterdir()} == content
    assert '2021-02-01T12:00:00Z/2021-02-28T12:00:00Z' in asked[0]
    asked.clear()
    (tmp_path / 'new/2021-02-09.nc').write_bytes(b'half')
    B.main(['fetch', '--first', '2021-02', '--last', '2021-02', '--folder', str(tmp_path / 'new')])
    assert asked[1:] == ['https://portal/2021-02-09'] and (tmp_path / 'new/2021-02-09.nc').read_bytes() == content['2021-02-09']
    content['2021-02-07'] = b'cut'
    with pytest.raises(OSError, match='3 bytes of 106'):
        B.fetch('2021-02-07', 'https://portal/2021-02-07', 106, tmp_path)
    assert not (tmp_path / '2021-02-07.nc').exists()
    del portal['features'][11]
    with pytest.raises(ValueError, match='2021-02-12'):
        B.catalogue('2021-02')
