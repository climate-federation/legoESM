"""Bank the additional ICON two-moment utility fixtures.

    python run_util.py fixtures LIBORACLE LIBACCESS OUTDIR
    python run_util.py compare DIR_A DIR_B
"""

import argparse
import ctypes as ct
from itertools import product
from pathlib import Path

import numpy as np

from legoesm import constants

_PARENT = Path(__file__).resolve().parents[1]
_BANKED = _PARENT / "banked" / "fixtures"
_F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")


def _call(lib, symbol, n, inputs, outputs):
    fn = getattr(lib, f"util_{symbol}")
    argtypes = {int: ct.c_int, float: ct.c_double}
    args = [n, *(arg if type(arg) in argtypes else np.array(arg, dtype=np.float64, order="F")
                 for arg in inputs)]
    fn.argtypes = [argtypes.get(type(arg), _F64) for arg in args] + [_F64] * len(outputs)
    fn.restype = None
    result = {name: np.empty(n, dtype=np.float64) for name in outputs}
    fn(*args, *result.values())
    return result


def _save(out, name, inputs, result):
    np.savez(out / f"util_{name}.npz", **{f"in_{k}": v for k, v in inputs.items()}, **result)


def _around(edge, step):
    """Probe the exact threshold, the nearest floats and the interior of a band."""
    return np.array([edge - step, np.nextafter(edge, -np.inf), edge,
                     np.nextafter(edge, np.inf), edge + step])


def _gamma(access, out):
    rows = []
    for a in (0.125, 0.5, 1.0, 2.75, 12.0, 40.0):
        xs = [0.0, 0.125, a, *_around(a + 1.0, 0.125), a + 8.0, 100.0]
        xs1 = [a, 0.125, 0.0, *([a] * 5), a + 9.0, 0.25]
        rows.extend(zip([a] * len(xs), xs, xs1))
    a, x, x1 = np.array(rows).T
    result = _call(access, "gamma", a.size, (a, x, x1), ("q", "gln", "upper", "interval"))
    _save(out, "gamma", dict(a=a, x=x, x1=x1), result)


def _parabolic(access, out):
    with np.load(_BANKED / "s2_gamtab.npz", allow_pickle=False) as bank:
        for key in ("rain_ltable1", "rain_ltable2", "rain_ltable3",
                    "graupel_ltable1", "graupel_ltable2"):
            lo, hi, g, gh, odx, odxh = (bank[f"{key}_{k}"] for k in
                                        ("x", "xhr", "igf", "igfhr", "odx", "odxhr"))
            dx, dxh = lo[1], hi[1]
            x = np.unique(np.r_[
                -0.5, _around(0.0, 0.002 * dxh), dxh * np.geomspace(1e-5, 1.0, 17),
                _around(hi[2], dxh / 4), _around(hi[-2], dxh / 4),
                _around(hi[-1], 0.004 * dxh), _around(lo[100], dx / 4),
                _around(lo[-3], dx / 4), _around(lo[-2], dx / 4),
                _around(lo[-1], 0.004 * dx), lo[-1] + dx,
            ])
            result = _call(access, "parabolic", x.size,
                           (lo.size, hi.size, x, lo, hi, g, gh, float(odx), float(odxh)),
                           ("lower", "upper"))
            _save(out, f"parabolic_{key}", dict(x=x), result)


def _legacy(access, out):
    with np.load(_BANKED / "s2_dmin.npz", allow_pickle=False) as bank:
        axes = [bank[f"x{i}"] for i in range(1, 5)]
        table = bank["ltable"]
    # Vary each coordinate around its clamps and one interior knot while
    # holding the other three coordinates inside their respective brackets.
    baseline = np.array([0.6 * x[2] + 0.4 * x[3] for x in axes])
    rows = [baseline]
    for k, axis in enumerate(axes):
        step = axis[1] - axis[0]
        edges = [*_around(axis[0], 0.004 * step), *_around(axis[-1], 0.004 * step),
                 *_around(axis[2], step / 3), axis[0] - step, axis[-1] + step]
        if k == 1:
            edges.append(axis[-1] - 0.05)
        if k == 2:
            edges.append(axis[0] + 5e-10)
        for value in edges:
            row = baseline.copy()
            row[k] = value
            rows.append(row)
    # Exercise the reference ordering when both early exits are true.
    rows.append([baseline[0], axes[1][-1], axes[2][0], baseline[3]])
    p, t, qw, qi = np.array(rows).T
    result = _call(access, "legacy", p.size,
                   (*(x.size for x in axes), *axes, table, p, t, qw, qi), ("out",))
    _save(out, "dmin_wetgrowth_graupel", dict(p=p, t=t, qw=qw, qi=qi), result)


def _fit_crossing(oracle, t_cold, t_warm, predicate):
    """Return the adjacent binary64 temperatures straddling a fit branch."""
    cold, warm = np.array([t_cold, t_warm]) + constants.T_freeze

    def on_cold_side(t):
        inputs = ([700e2], [t], [0.2e-3], [0.2e-3])
        return predicate(_call(oracle, "fit", 1, inputs, ("out",))["out"][0])

    assert on_cold_side(cold) and not on_cold_side(warm)
    while np.nextafter(cold, warm) < warm:
        middle = cold + (warm - cold) * 0.5
        if on_cold_side(middle):
            cold = middle
        else:
            warm = middle
    return cold, warm


def _gamma_and_fits(oracle, access, out):
    _gamma(access, out)
    _parabolic(access, out)
    _legacy(access, out)
    base = (1.42e-01, 0.314, 86.89371, 0.268325)
    coeff = np.repeat(np.array(base)[:, None], 5, axis=1)
    for i, value in enumerate(base):
        coeff[i, i + 1] = np.nextafter(value, np.inf)
    _save(out, "dmin_wetgrowth_fit_check", dict(coeff=coeff),
          _call(oracle, "fit_check", coeff.shape[1], (coeff,), ("out",)))
    rows = list(product((300e2, 700e2, 1000e2), (-30.0, -20.0, -10.0, 0.0, 5.0),
                        (0.0, 0.2e-3, 2e-3), (0.0, 0.2e-3, 2e-3)))
    rows.extend((700e2, tc, 0.2e-3, ice) for tc in (0.05, 0.5, 1.0, 4.0, 5.0, 7.0)
                for ice in _around(0.2e-3, 1.5e-6))
    p, tc, qw, qi = np.array(rows).T
    t = tc + constants.T_freeze
    cap = float(np.float32(0.9))
    extra = []
    for cold, warm, predicate, spacing in (
        (-19.7, -19.6, lambda y: y == cap, 0.005),
        (-0.04, 0.0, lambda y: y >= 0.0, 0.02),
    ):
        left, right = _fit_crossing(oracle, cold, warm, predicate)
        extra.extend((700e2, t_near, 0.2e-3, 0.2e-3)
                     for t_near in (left - spacing, left, right, right + spacing))
    extra.extend((700e2, constants.T_freeze + 0.05, liquid, ice)
                 for liquid, ice in product((-5e-10, -0.0, 0.0, 5e-10), (0.0, 2.5e-10, 1e-9)))
    p, t, qw, qi = np.vstack((np.column_stack((p, t, qw, qi)), extra)).T
    _save(out, "dmin_wetgrowth_fun", dict(p=p, t=t, qw=qw, qi=qi),
          _call(oracle, "fit", p.size, (p, t, qw, qi), ("out",)))


def _stick(oracle, out):
    thresholds = {
        0: (), 1: (0.0,), 2: (0.0,), 3: (-40.0, 0.0),
        4: (-4.0, -6.0, -9.0, -12.5, -17.0, -20.0, -30.0, -40.0),
        5: (0.0, -10.0, -15.0, -20.0, -40.0),
        7: (), 8: (-1.0, -6.0, -10.0, -12.5, -17.0, -20.0, -40.0),
        10: ((np.log10(0.2) + 0.7) / 0.035,),
    }
    for option in range(11):
        cut = thresholds[5 if option in (6, 9) else option]
        t = np.unique(np.r_[constants.T_freeze + np.array([-70.0, -60.0, -15.0, 0.0, 10.0]),
                            np.concatenate([_around(k + constants.T_freeze, 0.05)
                                            for k in cut]) if cut else []])
        result = _call(oracle, "stick", t.size, (option, t), ("out",))
        _save(out, f"e_stick_{option}", dict(t=t, istick=np.int64(option)), result)


def _other(oracle, out):
    x, y = np.array(list(product((0.0, 0.005, 0.02, 0.07), (0.0, 0.23, 0.51, 1.0)))).T
    a = np.array([0.4, 37.5, -0.51, 2.1, 1.4, -0.09, 3.0, 4.0, 5.0, 0.7])
    b = np.array([41.2, -0.31, 8.7, 1.3, -0.04, 1.0, 1.1, 1.2, 0.3])
    _save(out, "rat2do3", dict(x=x, y=y, a=a, b=b),
          _call(oracle, "rational", x.size, (x, y, a, b), ("out",)))

    t, p = np.array(list(product(constants.T_freeze + np.array([-80, -40, -20, 0, 10, 25]),
                                 (300e2, 700e2, 101325.0)))).T
    _save(out, "transport", dict(t=t, p=p),
          _call(oracle, "transport", t.size, (t, p),
                ("visc", "dv", "ka", "evap", "melt")))

    qh, rho, d = np.array(list(product((-1e-6, -0.0, 0.0, 1e-15, 1e-9, 1e-6, 2e-3),
                                    (300.0, 750.0, 917.0), (1e-4, 0.005, 0.02)))).T
    _save(out, "set_qnh_Dmean", dict(qh=qh, rho=rho, d=d),
          _call(oracle, "hail_number", qh.size, (qh, rho, d), ("out",)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("fixtures")
    fixtures.add_argument("liboracle", type=Path)
    fixtures.add_argument("libaccess", type=Path)
    fixtures.add_argument("outdir", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("a", type=Path)
    compare.add_argument("b", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        # Reuse the parent stage's shape/key/dtype/uint64 comparison.
        import sys

        sys.path.insert(0, str(_PARENT))
        from run_oracle import cmd_compare

        args.skip = None
        return cmd_compare(args)
    else:
        oracle, access = (ct.CDLL(str(p.resolve())) for p in (args.liboracle, args.libaccess))
        args.outdir.mkdir(parents=True, exist_ok=True)
        _gamma_and_fits(oracle, access, args.outdir)
        _stick(oracle, args.outdir)
        _other(oracle, args.outdir)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
