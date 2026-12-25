"""Fixture inputs of the ICON stochastic pattern generator oracle (RULES.md, votes D7, D8).

Every sequence case is a list of operations run in one fresh process:
    ("init", (year, month, day, hour, minute))   stochastic_pattern_init
    ("step",)                                    stochastic_pattern_step
    ("syn",)                                     stochastic_pattern_generator on all cells of the case
All namelist arrays have length 5, as at ICON's call site (mo_nwp_phy_init.f90:850).  Inputs use only
fixed numbers, seeded uniform draws and multiplications: no numpy exp/sin, so they do not depend on the CPU.
"""
import numpy as np

PI = 3.141592653589793
D2R = PI / 180.0
KM = 1.0e3
START = (2026, 1, 15, 0, 0)


def pad(*x, kind=float):
    return np.array(list(x) + [0] * (5 - len(x)), dtype=np.float64 if kind is float else np.int32)


def seq(nstep, synth=None):
    """init, synthesis, then nstep steps; synthesis after the step numbers in `synth` (default: all)."""
    ops = [("init", START), ("syn",)]
    for k in range(1, nstep + 1):
        ops.append(("step",))
        if synth is None or k in synth:
            ops.append(("syn",))
    return ops


def global_cells(n, seed):
    """Cells on the globe: both poles, the equator, both sides of the date line, points close to a pole."""
    lat = [0.5 * PI, -0.5 * PI, 0.0, 0.5 * PI - 1.0e-7, 1.0e-3 - 0.5 * PI, 0.25 * PI, -0.25 * PI, 0.0]
    lon = [0.0, 1.0, 0.0, PI, -PI, 0.5 * PI, -0.5 * PI, PI]
    r = np.random.default_rng(seed)
    m = n - len(lat)
    return (np.concatenate([lat, (2.0 * r.random(m) - 1.0) * 0.5 * PI]),
            np.concatenate([lon, (2.0 * r.random(m) - 1.0) * PI]))


def box_cells(n, seed, box):
    """Cells in a latitude / longitude box (degrees: south, north, west, east), its four corners first."""
    s, w = box[0] * D2R, box[2] * D2R
    hlat, hlon = (box[1] - box[0]) * D2R, (box[3] - box[2]) * D2R
    r = np.random.default_rng(seed)
    a, b = np.concatenate([[0, 0, 1, 1], r.random(n - 4)]), np.concatenate([[0, 1, 0, 1], r.random(n - 4)])
    return s + a * hlat, w + b * hlon


BASE = dict(limited_area=0, plam=1, msg_level=0, member=0, npat=1, dtime=360.0, box=None, ncell=36, cseed=1,
            istart=1, iend_off=0)
# ICON's namelist defaults (mo_nwp_phy_nml.f90:257-268) with one pattern (default spg_num = 0); plam is ignored on the globe
DEFAULT = dict(plength=pad(1000 * KM), ptime=pad(3600.0), pvar=pad(1.0), pmodes=pad(50, kind=int))
FIVE = dict(npat=5, ncell=16, plength=pad(2000 * KM, 1500 * KM, 1000 * KM, 800 * KM, 500 * KM),
            pvar=pad(0.3, 0.2, 0.2, 0.2, 0.1), pmodes=pad(6, 6, 6, 4, 5, kind=int))
GERMANY = (43.0, 58.0, -4.0, 20.0)       # an ICON-D2-like box
FOURIER = dict(limited_area=1, plam=1, box=GERMANY)

SEQUENCES = {
    "sph_default": dict(DEFAULT, ops=seq(3)),
    # the settings of ICON's own test run/checksuite.nwp/nwpexp.run_ICON_19_R2B4_cmip_forcing:270-280
    "sph_icon_test_settings": dict(npat=2, plength=pad(1000 * KM, 2000 * KM), ptime=pad(14400.0, 28800.0), pvar=pad(0.3, 0.1),
                                   pmodes=pad(5, 5, kind=int), cseed=17, ops=seq(2)),
    "sph_two_patterns_two_scales": dict(npat=2, plength=pad(1000 * KM, 500 * KM), ptime=pad(21600.0, 3600.7),
                                        pvar=pad(0.3, 0.1), pmodes=pad(30, 25, kind=int), member=3, cseed=2, ops=seq(2)),
    "sph_two_patterns_one_scale": dict(DEFAULT, npat=2, cseed=3, ops=seq(1)),
    "sph_long_underflow": dict(plength=pad(5000 * KM), ptime=pad(10800.0), pvar=pad(0.25), pmodes=pad(50, kind=int),
                               cseed=4, ops=seq(2)),
    "sph_short_capped": dict(plength=pad(40 * KM), ptime=pad(1800.0), pvar=pad(1.0), pmodes=pad(60, kind=int),
                             dtime=60.0, ncell=12, cseed=5, ops=seq(1)),
    "sph_full_band": dict(plength=pad(100 * KM), ptime=pad(3600.0), pvar=pad(1.0), pmodes=pad(0, 50, kind=int),
                          ncell=12, cseed=6, ops=seq(0)),
    "sph_five_scales_nstep3": dict(FIVE, ptime=pad(21600.0, 14400.0, 10800.0, 7200.0, 3700.0), dtime=300.0, cseed=7,
                                   ops=seq(7)),
    "sph_five_scales_nstep_cap": dict(FIVE, ptime=pad(1.0e5, 9.0e4, 7.2e4, 5.0e4, 3.6e4), cseed=8,
                                      ops=seq(11, synth=(9, 10, 11))),
    "sph_reinit": dict(FIVE, ptime=pad(21600.0, 14400.0, 10800.0, 7200.0, 3700.0), dtime=300.0, cseed=9, member=7,
                       ops=[("init", (2026, 1, 14, 21, 30)), ("syn",), ("step",), ("init", START), ("syn",),
                            ("step",), ("syn",), ("step",), ("syn",)]),
    "sph_subrange_messages": dict(DEFAULT, msg_level=30, istart=3, iend_off=2, dtime=24.3, cseed=10, ops=seq(1)),
    "sph_limited_area": dict(DEFAULT, limited_area=1, plam=0, box=GERMANY, dtime=100.1, cseed=11, ops=seq(1)),
    "fou_one_pattern": dict(FOURIER, plength=pad(500 * KM), ptime=pad(3600.0), pvar=pad(1.0), pmodes=pad(20, kind=int),
                            dtime=100.1, cseed=12, ops=seq(3)),
    "fou_two_patterns_two_scales": dict(FOURIER, npat=2, plength=pad(500 * KM, 150 * KM), ptime=pad(21600.0, 3600.7),
                                        pvar=pad(0.3, 0.1), pmodes=pad(12, 9, kind=int), dtime=20.0, cseed=13,
                                        ops=seq(2)),
    "fou_tall_box": dict(FOURIER, box=(40.0, 60.0, 5.0, 12.0), plength=pad(100 * KM), ptime=pad(1800.0), pvar=pad(0.5),
                         pmodes=pad(15, kind=int), dtime=60.0, cseed=14, ops=seq(1)),
    "fou_threshold": dict(FOURIER, plength=pad(500 * KM), ptime=pad(3600.0), pvar=pad(1.0e-28), pmodes=pad(8, kind=int),
                          cseed=15, ops=seq(2)),
    "fou_subrange_messages": dict(FOURIER, plength=pad(300 * KM), ptime=pad(3600.0), pvar=pad(1.0),
                                  pmodes=pad(10, kind=int), msg_level=30, istart=3, iend_off=2, cseed=16, ops=seq(1)),
}


def sequence(name):
    c = dict(BASE, **SEQUENCES[name])
    if c["box"] is None:
        c["clat"], c["clon"] = global_cells(c["ncell"], c["cseed"])
    else:
        c["clat"], c["clon"] = box_cells(c["ncell"], c["cseed"], c["box"])
    c["iend"] = c["ncell"] - c.pop("iend_off")
    r = np.random.default_rng(1000 + c["cseed"])
    c["spg0"] = 100.0 + np.floor(r.random((c["npat"], c["ncell"])) * 64.0)   # what the pattern array holds before the first call
    return c


# --- kernels alone ---------------------------------------------------------------------------------------------
def box_muller_uniforms():
    """All pairs of edge values (0, 2**-24 = the smallest non-zero value RANDOM_NUMBER returns, ... 1 - 2**-24), then
    400 seeded uniforms on the same 2**-24 lattice."""
    e = np.array([0.0, 2.0**-24, 2.0**-23, 0.25, 0.5, 0.75, 1.0 - 2.0**-23, 1.0 - 2.0**-24])
    pairs = np.stack(np.meshgrid(e, e, indexing="ij"), axis=-1).reshape(-1)
    rnd = np.random.default_rng(99).integers(0, 2**24, 400) * 2.0**-24
    return np.concatenate([pairs, rnd]).astype(np.float32)


Z = np.array([-1.0, -1.0 + 1.0e-9, -0.7, -0.5, -1.0e-3, 0.0, 0.1, 0.5, 0.8660254, 0.99, 1.0 - 1.0e-12, 1.0])
PLMON = {  # label: (lmax, csphase, cnorm, arguments); ICON calls it with (1, 0)
    "l0": (0, 1, 0, Z), "l1": (1, 1, 0, Z), "l2": (2, 1, 0, Z), "l10": (10, 1, 0, Z), "l60": (60, 1, 0, Z),
    "l250": (250, 1, 0, np.array([-0.3, 0.9, 1.0 - 1.0e-10])),
    "l10_phase": (10, -1, 0, Z), "l10_complex": (10, 1, 1, Z)}
PLMON_ERRORS = {  # label: (size of p, lmax, z, csphase)
    "short_array": (65, 10, 0.5, 1), "negative_degree": (66, -1, 0.5, 1), "argument_above_one": (66, 10, 1.0 + 2.0**-52, 1),
    "bad_phase": (66, 10, 0.5, 0)}
PLMINDEX_LMAX = 12
