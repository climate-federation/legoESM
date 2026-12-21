"""Generate and compare standalone ICON dmin fixtures.

    python run_dmin.py fixtures LIBORACLE LIBACCESS OUTDIR
    python run_dmin.py compare DIR_A DIR_B

The raw fixtures use float64 and int64 arrays for uint64 comparison. The
resampled hail fixture records per-field SHA-256 digests and array metadata.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

_SHAPE = (8, 23, 48, 48)
_AXES = ("x1", "x2", "x3", "x4")
_STEMS = ("hail", "graupel")
_RESAMPLED_DIGEST = "dmin_hail_resampled_digest.json"
_MISS_THRESH, _DIAMETER_CAP = -900.0, 999.99
_HELPERS = ("dwg_fpi", "vent_v", "e_colli", "e_collw", "vfall_graupel", "Cice", "Cwater",
            "diff_vap_air", "dyn_visc_air", "esat_i", "esat_w", "esat_w_bolton", "Lh_m",
            "Lh_s", "Lh_e", "conduct_air", "conduct_water", "linint")
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_L = np.ctypeslib.ndpointer(dtype=np.int64, flags="F_CONTIGUOUS")
_I = C.c_int
_T_0C = 273.16  # const-ok: ICON wet-growth origin, not the lookup's Kelvin conversion
_RELEASE_FILE = (
    Path(__file__).resolve().parents[4] / "packages/atmosphere/legoesm/atmosphere/physics"
    "/microphysics/data/dmin_wetgrowth_graupelhail_cosmo5.nc"
)


def _binding(library, name, argtypes):
    fn = getattr(library, name)
    fn.argtypes = argtypes
    fn.restype = None
    return fn


def _lookup_arrays(shape):
    return dict(n=np.asarray(shape, dtype=np.int64),
                **{key: np.empty(size, dtype=np.float64) for key, size in zip(_AXES, shape)},
                ltable=np.empty(shape, dtype=np.float64, order="F"))


def _table_args(table):
    return [*map(int, table["n"]), *(table[k] for k in (*_AXES, "ltable"))]


def _call_lookup(library, kind):
    table = _lookup_arrays(_SHAPE)
    params = np.empty(4)
    fn = _binding(library, "dmin_oracle_lookup", [_I] * 5 + [_P] * 6)
    fn(kind, *_table_args(table), params)
    return table, params


def _call_iterations(library, table, params):
    output = np.empty(_SHAPE, dtype=np.float64, order="F")
    counts = np.empty(_SHAPE, dtype=np.int64, order="F")
    fn = _binding(library, "dmin_oracle_iterations", [_I] * 4 + [_P] * 5 + [_L, _P])
    fn(*_SHAPE, *(table[k] for k in _AXES), params, counts, output)
    return dict(before_fill=output, counts=counts)


def _call_resampled(library):
    table = _lookup_arrays((_SHAPE[0], 61, *_SHAPE[2:]))
    spacing = np.empty(8)
    fn = _binding(library, "dmin_oracle_resampled_hail", [_I] * 4 + [_P] * 6)
    # ICON's initializer writes a temporary NetCDF file with a time-stamped
    # header, then reads it back. Use an empty scratch cwd for that call.
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="icon-dmin-") as tmp:
        try:
            os.chdir(tmp)
            fn(*_table_args(table), spacing)
        finally:
            os.chdir(cwd)
    table.update(zip(("dx1", "dx2", "dx3", "dx4", "odx1", "odx2", "odx3", "odx4"), spacing))
    return table


def resampled_digests(table):
    """Hash each field's little-endian uint64 bytes in C order and record its metadata."""
    digests = {}
    for key, value in table.items():
        array = np.asarray(value)
        bits = array.view(np.uint64).astype("<u8", copy=False)
        digests[key] = dict(shape=list(array.shape), dtype=array.dtype.name,
                            sha256=hashlib.sha256(bits.tobytes(order="C")).hexdigest())
    return digests


def _edges(*knots):
    return [x for k in knots for x in (np.nextafter(k, -np.inf), k, np.nextafter(k, np.inf))]


def _helper_inputs(tables, params):
    p, t, qw, qi = (tables[0][name] for name in _AXES)
    tk = t + _T_0C
    temperatures = tk[:, None]
    # Input diameter includes its start value and sizes around the iteration's
    # wet-growth range. The last Celsius input probes the zero-update edge.
    dwg = [(a, b, c, d, diameter, temp, pres, water, ice)
           for (a, b, c, d), diameter, temp, pres, (water, ice) in product(
               params, (5e-4, 5e-3, 5e-2), t[[0, 10, 21, 22]], p[[0, -1]],
               ((qw[0], qi[0]), (qw[0], qi[-1]), (qw[-1], qi[0]), (qw[-1], qi[-1])))]
    extremes = []
    for table, geometry in zip(tables, params):
        diameter = table["ltable"]
        valid = (diameter > 0.0) & (diameter < _DIAMETER_CAP)
        smallest = np.argmin(np.where(valid, diameter, np.inf))
        largest = np.argmax(np.where(valid, diameter, -np.inf))
        for index in (smallest, largest):
            i, j, k, l = np.unravel_index(index, diameter.shape)
            extremes.append((*geometry, diameter[i, j, k, l], t[j], p[i], qw[k], qi[l]))
    dwg.extend(extremes)
    velocity = list(dict.fromkeys(row[:7] for row in dwg))
    ventilation = list(product((0.001, 0.005, 0.05), (0.4, 1.0, 1.4), tk[[0, -1]], (0.0, 0.01, 0.1, 2.0, 20.0)))
    ventilation.extend((row[4], 1.0, row[5] + _T_0C, 20.0) for row in extremes)
    ice_knots = (173.16, 183.16, 193.16, 203.16, 213.16, 223.16,
                 233.16, 243.16, 253.16, 263.16, _T_0C)
    water_knots = (223.16, 233.16, 243.16, 253.16, 263.16,
                   _T_0C, 283.16, 293.16, 303.16, 313.16, 323.16)

    def temperature_cases(*extra):
        return np.concatenate((tk, extra))[:, None]

    return (
        dwg,
        # Include a low Re point and both sides of chi=1.4 for T near 0 C,
        # rho=1.0 and D=1 mm. The edge velocity is set from the access helper.
        ventilation,
        temperature_cases(*_edges(_T_0C)),
        temperatures,
        velocity,
        temperature_cases(*_edges(*ice_knots)),
        temperature_cases(*_edges(*water_knots)),
        tuple(product(tk, p)),
        temperature_cases(*_edges(203.16, 313.16)),
        temperature_cases(*_edges(7.66 + 1e-6), 100.0),
        temperature_cases(*_edges(35.86 + 1e-6), 100.0),
        temperature_cases(*_edges(29.66 + 1e-6), 100.0),
        temperature_cases(*_edges(*water_knots[:6])),
        temperature_cases(*_edges(*ice_knots)),
        temperature_cases(*_edges(*water_knots)),
        temperatures,
        temperature_cases(*_edges(_T_0C, _T_0C + 60.0), 303.16),
        [(2.0, 4.0, 3.0, 7.0, x) for x in (2.0, 3.0, 4.0, 7.0, 8.0)]
        + [(2.0, 4.0, 0.0, step, step * 0.5) for step in (0.0, *_edges(1e-20))],
    )


def _call_helpers(lib, tables, params):
    fn = _binding(lib, "dmin_oracle_helper", [_I, _I, _I, _P, _P])
    viscosity, temperature = np.empty(1), np.array([_T_0C])
    fn(_HELPERS.index("dyn_visc_air") + 1, 1, 1, temperature, viscosity)
    threshold = (1.4 / (0.71 ** 0.33333)) ** 2 * viscosity[0] / 0.001
    inp = {}
    out = {}
    for index, (name, cases) in enumerate(zip(_HELPERS, _helper_inputs(tables, params)), 1):
        if name == "vent_v":
            step = 4 * np.spacing(threshold)
            cases = (*cases, *((0.001, 1.0, _T_0C, v) for v in (threshold - step, threshold, threshold + step)))
        rows = np.ascontiguousarray(cases, dtype=np.float64)
        n, nargs = rows.shape
        y = np.empty(n)
        fn(index, n, nargs, rows.T, y)
        inp[f"in_{name}"] = rows
        out[f"out_{name}"] = y

    loc = _binding(lib, "dmin_oracle_locate", [_I, _I, _P, _P, _L])
    axis = np.array([-2.0, -0.5, 1.0, 3.0])
    axes = np.stack((axis, axis[::-1], [-2.0, -0.5, -0.5, 3.0]))
    x = np.array([*_edges(*axis), 0.0])
    y = np.empty((len(axes), len(x)), dtype=np.int64)
    for a, result in zip(axes, y):
        loc(a.size, x.size, a, x, result)
    return dict(**inp, **out, in_locate_axis=axes, in_locate=x, out_locate=y)


def _call_filebases(lib, params):
    fn = _binding(lib, "dmin_oracle_filebase", [_I, C.c_char_p, _P, C.POINTER(C.c_char)])
    cases = [
        (b"dmin_wetgrowth_lookup", params[0]),
        (b" table   ", params[1]),
        (b"", params[1]),
        (b"x" * 295 + b"     ", params[0]),
        (b"rounding", np.array([0.99996, -1.25, -99.75, 0.00005])),
        (b"width", np.array([-9.1, 999999999.125, 10.125, -100.0])),
    ]
    output = np.empty((len(cases), 300), dtype=np.int64)
    base = np.full((len(cases), 300), ord(" "), dtype=np.int64)
    for i, (basename, values) in enumerate(cases):
        buf = C.create_string_buffer(300)
        fn(len(basename), basename, values, buf)
        base[i, :len(basename)] = np.frombuffer(basename, dtype=np.uint8)
        output[i] = np.frombuffer(buf.raw, dtype=np.uint8)
    return dict(in_basename=base, in_basename_n=np.array([len(x) for x, _ in cases], dtype=np.int64),
                in_geometry=np.stack([a for _, a in cases]), out_filebase=output)


def _release_report(table):
    from scipy.io import netcdf_file

    with netcdf_file(_RELEASE_FILE, "r", mmap=False) as dataset:
        file = dataset.variables
        variable = file["Dmin_wetgrowth_table"]
        release_mm = variable.data.transpose(3, 2, 1, 0).astype(np.float64)
        release = release_mm * 0.001
        axes = [file[k].data.astype(np.float64) * factor
                for k, factor in zip(("p", "T", "qw", "qi"), (100.0, 1.0, 0.001, 0.001))]
        axis_gaps = [float(np.max(np.abs(table[k] - values))) for k, values in zip(_AXES, axes)]
        generated = table["ltable"]
        gap = np.abs(generated - release)
        where = tuple(map(int, np.unravel_index(int(gap.argmax()), gap.shape)))
        valid = np.abs(release_mm - float(variable._FillValue)) >= 1e-6
        print(f"RESULT release generation max absolute difference {gap[where]:.17g} m "
              f"at {where} (generated {generated[where]:.17g} m, release {release[where]:.17g} m); "
              f"max excluding release fill {gap[valid].max():.17g} m; "
              f"release fill entries {np.count_nonzero(~valid)}, axis max gaps {axis_gaps}")


def make_fixtures(oracle_path, access_path, out):
    out.mkdir(parents=True, exist_ok=True)
    oracle, access = (C.CDLL(str(Path(p).resolve())) for p in (oracle_path, access_path))
    tables, params = zip(*(_call_lookup(oracle, kind) for kind in (1, 2)))
    for species, table, geometry in zip(_STEMS, tables, params):
        diag = _call_iterations(access, table, geometry)
        counts = diag["counts"]
        before = diag["before_fill"]
        filled = before < _MISS_THRESH
        # A disagreement on a valid replayed cell means the diagnostics do
        # not describe the same computation as the unmodified public oracle.
        np.testing.assert_array_equal(before[~filled].view(np.uint64),
                                      table["ltable"][~filled].view(np.uint64))
        rows = np.argwhere(np.any(filled, axis=3))
        print(f"RESULT {species}: {int(counts.sum())} iterations, initial misses {int(filled.sum())}, "
              f"filled (p,t,qw) rows {len(rows)}, pressure indices {np.unique(rows[:, 0]).tolist()}, "
              f"temperature indices {np.unique(rows[:, 1]).tolist()}, "
              f"post-fill misses {np.count_nonzero(table['ltable'] < _MISS_THRESH)}, "
              f"caps {np.count_nonzero(table['ltable'] == _DIAMETER_CAP)}, max iterations {counts.max()}")
        np.savez_compressed(out / f"dmin_{species}.npz", **table, in_geometry=geometry,
                            counts=counts, miss_mask=filled.astype(np.int64))
    np.savez_compressed(out / "dmin_helpers.npz", **_call_helpers(access, tables, params))
    np.savez_compressed(out / "dmin_filebase.npz", **_call_filebases(oracle, params))
    digests = resampled_digests(_call_resampled(oracle))
    (out / _RESAMPLED_DIGEST).write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
    _release_report(tables[1])


def compare(a, b):
    names_a, names_b = (
        {p.name for p in directory.glob("dmin_*.npz")} | {p.name for p in directory.glob(_RESAMPLED_DIGEST)}
        for directory in (a, b)
    )
    if not names_a or names_a != names_b:
        print("RESULT dmin compare: fixture file sets differ or are empty")
        return 4
    digests_match = True
    if _RESAMPLED_DIGEST in names_a:
        left, right = (json.loads((directory / _RESAMPLED_DIGEST).read_text()) for directory in (a, b))
        if not left or left.keys() != right.keys():
            print(f"RESULT dmin compare: {_RESAMPLED_DIGEST} key sets differ or are empty")
            return 4
        changed = [key for key in sorted(left) if left[key] != right[key]]
        for key in changed:
            print(f"  differs: {_RESAMPLED_DIGEST}:{key} digest, dtype or shape")
        print(f"RESULT dmin compare: {len(left) - len(changed)}/{len(left)} digests equal")
        digests_match = not changed
    total, differences = 0, 0
    for name in sorted(names_a - {_RESAMPLED_DIGEST}):
        with np.load(a / name) as left, np.load(b / name) as right:
            if not left.files or set(left.files) != set(right.files):
                print(f"RESULT dmin compare: {name} key sets differ or are empty")
                return 4
            for key in left.files:
                total += 1
                x, y = left[key], right[key]
                if x.shape != y.shape or x.dtype != y.dtype or x.dtype not in (np.float64, np.int64):
                    differences += 1
                    print(f"  differs: {name}:{key} dtype or shape")
                    continue
                mismatches = np.count_nonzero(x.view(np.uint64) != y.view(np.uint64))
                if mismatches:
                    differences += 1
                    print(f"  differs: {name}:{key} mismatched entries {mismatches}/{x.size}")
    if total:
        print(f"RESULT dmin compare: {total - differences}/{total} arrays bitwise equal")
    return 4 if differences or not digests_match else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("fixtures")
    fixtures.add_argument("liboracle", type=Path)
    fixtures.add_argument("libaccess", type=Path)
    fixtures.add_argument("out", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("a", type=Path)
    comparison.add_argument("b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare(args.a, args.b)
    make_fixtures(args.liboracle, args.libaccess, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
