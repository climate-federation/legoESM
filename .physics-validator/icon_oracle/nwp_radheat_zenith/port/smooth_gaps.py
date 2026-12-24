"""RULE 5 gaps of the smoothed ICON radheat port (the other ICON ports' method, votes S6, S7).

Per width field and case: the port with that field at its default (the other 0) vs both 0 (the
oracle-bitwise hard form), x64, XLA's own exp/log, under ICON_EXACT_XLA_FLAGS
(tests/atmosphere/conftest.py).  Gap per column = max over the outputs and levels of
|smooth - hard| / max|hard| of that output over the case.  ``all_default``: both fields at their
default.  Only non-zero columns are stored.

Cases: the 14 banked radheat fixtures, and ``probe``: a SYNTHETIC set that is not oracle output, one
column per MAX/MIN operand pair and one for ``tqv > 15``, placed inside that switch's band and
outside all the others (PROBES), because the fixtures need not hit a 1 % band.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON
"""
import argparse
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("radheat_zenith_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
rh = cp.rh
FIELDS = tuple(rh.ICON_RADHEAT_HARD_LIMIT)
CONFIGS = {f: rh.IconRadheatConfig(**dict(rh.ICON_RADHEAT_HARD_LIMIT, **{f: rh.IconRadheatConfig._field_defaults[f]}))
           for f in FIELDS}
CONFIGS["all_default"] = rh.IconRadheatConfig()

# probe column -> (width field, what differs from BASE): q = net surface transmissivity / (1 - albedo),
# diff = diffuse transmissivity, mu / mu_slope = cos(zenith) / on the slope, tqv and path in kg/m2
BASE = dict(q=0.6, diff=0.2, mu=0.5, mu_slope=0.6, tqv=5.0, path=0.02)
PROBES = {
    "solrad_q_floor": ("limiter_rel_width", dict(q=0.1001, diff=0.02)),
    # little direct beam on a slope towards a low sun (angle ratio 9): the smoothed beam is amplified 8 times
    "solrad_q_diffuse": ("limiter_rel_width", dict(q=0.4012, diff=0.4, mu=0.05, mu_slope=0.45)),
    "solrad_floor_diffuse": ("limiter_rel_width", dict(q=0.01, diff=0.0997)),
    "cos_zenith_floor": ("limiter_rel_width", dict(mu=1.001e-5, mu_slope=5.0e-5)),
    "angle_ratio_cap": ("limiter_rel_width", dict(mu=0.05, mu_slope=0.501)),
    "tqv_log_floor": ("limiter_rel_width", dict(tqv=1.001)),
    "cloud_path_floor": ("limiter_rel_width", dict(path=1.009e-3)),
    "cloud_path_cap": ("limiter_rel_width", dict(path=0.3015)),
    "tqv_regime": ("comparison_rel_width", dict(tqv=15.15)),
}


def probe():
    """``(arrays, static)`` of ``icon_radheat`` for the PROBES columns: 4 layers, cloud liquid in the
    third only, surface 2 K warmer than at the radiation call."""
    v = {k: np.array([dict(BASE, **d)[k] for _, d in PROBES.values()]) for k in BASE}
    n, g = len(PROBES), rh.constants.g_icon
    p_half = np.tile(np.array([100.0, 3.0e4, 6.0e4, 8.5e4, 1.0e5]), (n, 1))
    dp = np.diff(p_half, axis=1)
    qv = np.repeat((v["tqv"] * g / (p_half[:, -1] - p_half[:, 0]))[:, None], 4, axis=1)
    qc = np.zeros_like(dp)
    qc[:, 2] = v["path"] * g / dp[:, 2]
    albedo = np.full(n, 0.2)
    trm = (v["q"] * (1.0 - albedo))[:, None] * np.array([1.3, 1.2, 1.1, 1.05, 1.0])
    one = np.ones(n)
    arrays = dict(
        air_mass=dp / g, qv=qv, toa_insolation=600.0 * one, sw_transmissivity=trm,
        lw_net_flux=np.tile(np.array([-240.0, -200.0, -150.0, -100.0, -60.0]), (n, 1)),
        emissivity=0.98 * one, T_sfc=302.0 * one, T_sfc_rad=300.0 * one, qc=qc, qi=np.zeros_like(dp), p_half=p_half,
        lw_up_sfc_rad=450.0 * one, trsol_up_toa=0.3 * one, trsol_up_sfc=0.1 * one, trsol_nir_sfc=0.25 * one,
        trsol_vis_sfc=0.25 * one, trsol_par_sfc=0.2 * one, trsol_dn_sfc_diff=v["diff"], trsol_clr_sfc=0.7 * one,
        albedo=albedo, cos_zenith=v["mu"], cos_zenith_slope=v["mu_slope"], shading_mask=0.5 * one)
    return {k: jnp.asarray(a) for k, a in arrays.items()}, dict(c_dry=717.6, c_vapor=1407.95, nh_corr=True,
                                                              islope_rad=3)


def cases(fdir):
    """``(name, arrays, static, first column, stop column)``."""
    for f in sorted(Path(fdir).glob("*.npz")):
        z = np.load(f)
        if "set_kind" not in z.files:                    # the zenith sequences have no smoothed switch
            yield (f.stem, *cp.radheat_inputs(z), int(z["set_jcs"]) - 1, int(z["set_jce"]))
    yield ("probe", *probe(), 0, len(PROBES))


def run(arrays, static, config):
    """The outputs the port returns, as numpy arrays."""
    out = jax.jit(lambda a: rh.icon_radheat(**a, **static, config=config))(arrays)
    return {k: np.asarray(v) for k, v in out._asdict().items() if v is not None}


def column_gap(soft, hard, cols):
    """Gap of every column of the block; columns outside ``cols`` count as 0."""
    gap = np.zeros(hard["sw_net_sfc"].shape[0])
    for k in hard:
        s, h = (a[k][cols].reshape(cols.stop - cols.start, -1) for a in (soft, hard))
        if not (np.isfinite(s).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        gap[cols] = np.maximum(gap[cols], np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300))
    return gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write")
    a = ap.parse_args()
    gaps, largest = {f: {} for f in CONFIGS}, {}
    for name, arrays, static, lo, hi in cases(a.fixture_dir):
        cols = slice(lo, hi)
        hard = run(arrays, static, cp.HARD)
        for f, cfg in CONFIGS.items():
            soft = run(arrays, static, cfg)
            g = column_gap(soft, hard, cols)
            gaps[f][name] = {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
            for k in hard:                               # largest absolute change per output, for the docstring
                d = np.abs(soft[k][cols] - hard[k][cols])
                key = (f, "probe" if name == "probe" else "bank", k)
                if d.size and d.max() > largest.get(key, (0.0,))[0]:
                    i = np.unravel_index(np.argmax(d), d.shape)
                    largest[key] = (float(d.max()), name, i[0] + lo, float(hard[k][cols][i]))
            if name == "probe":
                print(f"PROBE {f}: " + ", ".join(f"{s} {v:.3e}" for s, v in zip(PROBES, g)))
    for f, per in gaps.items():
        print(f"RESULT gap {f}: max {max(max(v.values(), default=0.0) for v in per.values()):.3e} over "
              f"{sum(map(len, per.values()))} columns with a gap in {sum(map(bool, per.values()))} of {len(per)} cases")
    for (f, where, k), (d, name, col, h) in sorted(largest.items()):
        print(f"RESULT largest {f} {where} {k}: {d:.6e} (hard {h:.6e}) in {name} column {col}")
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
