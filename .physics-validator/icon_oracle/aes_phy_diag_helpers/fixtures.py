"""Fixture inputs of the ICON mo_aes_phy_diag oracle (RULES.md "Fixtures"; votes F1, F2).

numpy only.  ``CASES`` rows are ``(name, kind, maker arguments, settings)`` with kind
``"dn"`` (droplet_number: pfull (ncol, nlev), sftlf, sftgif (ncol,)) or ``"cv"``
(get_cvair: qtrc (ncol, nlev, ntracer), mair (ncol, nlev)).
"""
import numpy as np

NCOL, NLEV = 48, 40
TINY = 5e-324                      # smallest positive double
P_IF, P_CAP = 80000.0, 10000.0     # mo_aes_phy_diag.f90:189 IF (p < 80000); :180 MIN(8, 80000/p) caps at p <= 10000


def _near(x):
    return [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]


# every threshold column holds all of these (the odd case then overwrites nine levels per column)
P_THRESHOLD = [0.0, TINY, 1.0, *_near(P_CAP), P_IF / np.sqrt(8.0), *_near(P_IF), 101325.0, 110000.0]
MASKS = [0.0, -0.0, TINY, -1.0, 0.5, 1.0]            # sftlf, sftgif (ICON tests "> 0")
P_ODD = [np.nan, np.inf, -np.inf, -0.0, -TINY, -1.0, -P_CAP, -P_IF, -110000.0]
MASKS_ODD = [np.nan, np.inf, -np.inf, 0.0, 1.0, -0.5]
ALT_NUMBERS = (55.5, 220.25, 97.0, 41.5)             # cn1lnd, cn2lnd, cn1sea, cn2sea: distinct, cn1sea > cn2sea
# Votes E1, E3. Land: zn1 = 0, so the capped value 1e6 * 220.25 * exp(-63) is the whole output where MIN(8, .) acts.
# Sea: fl(1e6 * (15.02 + (60.07 - 15.02))) = 60069999.99999999 is not fl(60.07 * 1e6), so "<" shows at 80000 Pa.
EDGE_NUMBERS = (0.0, 220.25, 15.02, 60.07)
SPECIES = ("qv", "qc", "qi", "qr", "qs", "qg")       # order of the oracle's iq argument


def droplet_inputs(seed, odd=False):
    """Columns 0..23: log-spaced levels from 1 Pa to a surface pressure of 520-1050 hPa.
    Columns 24..47: all ``P_THRESHOLD`` values plus random pressures, shuffled.  Column j
    carries the mask pair ``(MASKS[j % 6], MASKS[(j // 6) % 6])``: columns 0..35 hold all
    36 pairs and the threshold columns hold the four land/glacier truth combinations.
    ``odd``: the non-finite / negative values of ``P_ODD`` and ``MASKS_ODD`` instead."""
    rng = np.random.default_rng(seed)
    half = NCOL // 2
    pfull = np.empty((NCOL, NLEV))
    ps = rng.uniform(52000.0, 105000.0, half)
    pfull[:half] = np.exp(np.linspace(0.0, np.log(ps), NLEV)).T
    for j in range(half, NCOL):
        rest = np.exp(rng.uniform(0.0, np.log(110000.0), NLEV - len(P_THRESHOLD)))
        pfull[j] = rng.permutation(np.concatenate([P_THRESHOLD, rest]))
    if odd:
        for j in range(NCOL):
            pfull[j, rng.permutation(NLEV)[:len(P_ODD)]] = P_ODD
    masks = np.array(MASKS_ODD if odd else MASKS)
    j = np.arange(NCOL)
    return dict(pfull=pfull, sftlf=masks[j % 6], sftgif=masks[(j // 6) % 6])


def cvair_inputs(seed, ntracer, iq):
    """Columns 0..29, 46, 47: log-uniform moist air (each condensate zero with probability 1/2 per cell).
    30: dry.  31..36: one species alone.  37: qv = 1.  38: species summing to exactly 1.
    39: sum 1.5.  40, 41: small negative / mixed-sign values.  42..45: mair = 0, -0, 1e-3, 1e5.
    ``iq``: 1-based slot of each ``SPECIES`` in ``qtrc``; other slots hold large values."""
    rng = np.random.default_rng(seed)
    shape = (NCOL, NLEV)

    def logu(lo, hi, shp=shape):
        return np.exp(rng.uniform(np.log(lo), np.log(hi), shp))

    q = {"qv": logu(1e-6, 2.5e-2)}
    for s in SPECIES[1:]:
        q[s] = logu(1e-9, 2e-3) * (rng.random(shape) < 0.5)
    mair = logu(0.5, 3000.0)

    def setcol(col, values):
        for s, v in zip(SPECIES, values):
            q[s][col] = v

    setcol(30, [0.0] * 6)
    for i in range(6):
        setcol(31 + i, [logu(1e-6, 2e-2, NLEV) if k == i else 0.0 for k in range(6)])
    setcol(37, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    setcol(38, [0.5, 0.125, 0.125, 0.125, 0.0625, 0.0625])
    setcol(39, [0.25] * 6)
    setcol(40, [-1e-12] * 6)
    setcol(41, [q["qv"][41], -1e-9, 1e-9, -1e-15, 0.0, -0.0])
    for col, value in zip((42, 43, 44, 45), (0.0, -0.0, 1e-3, 1e5)):
        mair[col] = value
    qtrc = rng.uniform(1e2, 1e4, shape + (ntracer,))
    for s, slot in zip(SPECIES, iq):
        qtrc[:, :, slot - 1] = q[s]
    return dict(qtrc=qtrc, mair=mair)


CASES = (
    ("dn_default", "dn", dict(seed=11), dict(cn=None)),              # None: ICON's compiled default numbers
    ("dn_alt", "dn", dict(seed=12), dict(cn=ALT_NUMBERS)),
    ("dn_nonfinite", "dn", dict(seed=13, odd=True), dict(cn=EDGE_NUMBERS)),   # vote E3
    ("dn_edges", "dn", dict(seed=14), dict(cn=EDGE_NUMBERS)),
    ("cv_default", "cv", dict(seed=21, ntracer=6, iq=(1, 2, 3, 4, 5, 6)), {}),   # mo_advection_utils.f90:362-391
    ("cv_permuted", "cv", dict(seed=22, ntracer=9, iq=(7, 3, 9, 1, 4, 6)), {}),
)
