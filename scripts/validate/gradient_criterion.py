"""Is a reverse-mode gradient right, wrong, or not decidable by finite differences? (#2679)

A finite difference is a fair reference only where the function is smooth between
its points.  A climate model has switches (a whole number of fall sub-steps, a
threshold): where one lies between the points, an output entry jumps or has a kink
and its central difference is not the derivative at ``x``.  :func:`judge_gradient`
gives one verdict per window and output field, in two parts.

**1. Which entries have a usable reference (forward runs only, no gradient).**
``f`` is run at ``x``, at ``x`` moved by one ulp ``ULP_DRAWS`` times (the rounding error
of each entry), and for every step ``h`` at ``x +- h v``, ``x +- h/2 v``, ``x +- h/4 v``.
On each side of ``x`` the one-sided quotients ``D1, D2, D3`` at ``h, h/2, h/4`` must
CONVERGE: ``|D2 - D3| <= 2/3 |D1 - D2|`` + rounding.  Halving the step halves the change
for a differentiable function; a jump or a kink nearer than ``h/4`` doubles it.  2/3 is
the largest ratio for which the limit of the sequence lies within ``|D2 - D3|`` of the
extrapolated value ``2 D3 - D2``, if the ratio persists below ``h/4``: that change is taken
as the bound for the error of the reference (or half the change before, if larger).

- smooth: both sides converge to one value.  Reference: central difference at h/4,
  whose error is bounded by twice its last change (all that a ratio of 2/3 leaves).
- one-sided: only one side converges.  The switch is on the other side, so the
  derivative at ``x`` is the limit of this side.
- undecided: no step gives either, the sides converge to two values (a kink at ``x``), or
  two steps give references that differ by more than their bounds.  All that is known
  is the range of the quotients: its middle, plus or minus half its width.

Each other entry takes the step whose reference has the smallest error bound ``b`` =
last change with the step + rounding error times a Student t quantile.

**2. The verdict.**  Reverse mode gives ``P(w) = <d(sum w f)/dx, v>`` for any weights
``w``.  Each field gets ``WEIGHT_DRAWS`` sets of standard normal weights.  Independent
normal weights turn any vector ``e`` into a normal number with standard deviation
``|e|``, whether ``e`` sits in all entries or in one.  So for ``r = |P(w) - sum(w reference)|``

- the residual ``r`` of a right gradient stays below the tolerance ``T = |b|`` times a
  normal quantile (total false-alarm rate ``ALPHA``);
- the gradient's response is off by less than ``sqrt(sum(r^2) / chi2) + |b|`` with
  confidence ``1 - ALPHA`` (for each window and field by itself).

The second bound is taken twice: on the entries with a reference, and on the undecided
ones with the middle of the range as reference and its half width as ``b``.
``error_below`` is the sum over the norm of the reference, and the verdict is

- RIGHT: ``error_below`` is at most ``LIMIT``.  A smaller mismatch that is resolved is
  reported (``mismatch`` above ``tolerance``), it does not matter for the verdict.
- WRONG: not right, and ``r`` exceeds ``T`` on the entries with a reference by more than the
  scatter of the gradient itself under one-ulp moves of ``x``; or a value is not finite.
  There is an error, and it is not certified to be below ``LIMIT``; ``mismatch`` estimates
  it.  ``error_below`` is typically four times the error, so WRONG starts near LIMIT / 4.
- NOT_DECIDABLE: neither.  The undecided entries could hide an error above ``LIMIT``, or
  the differences are too coarse to see it, or the gradient scatters by as much, or
  no run moves the field and yet its gradient is not zero (a leak, or a response
  lost in a cancellation).
- NO_RESPONSE: the field moves by no more than its tolerance; nothing was checked.

One-sided and undecided entries are counted and listed.  Undecided entries come from
forward runs alone, so a wrong gradient cannot make itself undecided, and what it could
hide in them is part of ``error_below``.  ``ALPHA`` and ``LIMIT`` are what is asked of the
check: 0.1 % is one wrong entry among a million.  The tolerances are measured; the
steps, the numbers of draws and the shape of the test are choices.

Limits, as for every finite-difference test.  One random direction ``v`` is tested, not
the whole Jacobian.  Structure that leaves no trace at any of the points is not seen.
A one-sided reference assumes one switch near ``x`` in that entry: an ``x`` exactly on a
second switch can turn a right gradient into WRONG.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

ALPHA = 0.05        # false-alarm rate over all tests; 1 - confidence of each bound
LIMIT = 1e-3        # largest error, as a share of the field's response, of a right gradient
ULP_DRAWS = 8       # one-ulp runs behind each rounding estimate
WEIGHT_DRAWS = 2    # independent projections per field
MAX_RATIO = 2.0 / 3.0
LISTED = 10         # entries printed per field and window, largest first

RIGHT, WRONG = "RIGHT", "WRONG"
NOT_DECIDABLE, NO_RESPONSE = "NOT_DECIDABLE", "NO_RESPONSE"
CLASSES = ("smooth", "one_sided", "undecided")
EXIT_NOTHING_CHECKED = 4

_POINTS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)      # steps in units of h


def one_ulp(x, seed=0):
    """``x`` with every entry moved to its adjacent representable value
    (exactly one ulp, zeros included), random direction; ``seed`` picks the
    direction pattern (fixed seeds: the draws are reproducible)."""
    def move(a, key):
        up = jax.random.rademacher(key, a.shape, a.dtype) > 0
        return jnp.where(up, jnp.nextafter(a, jnp.inf), jnp.nextafter(a, -jnp.inf))
    return {k: move(a, jax.random.fold_in(jax.random.PRNGKey(j), seed))
            for j, (k, a) in enumerate(sorted(x.items()))}


def _quotient(s):
    """Weights on ``_POINTS`` of the one-sided quotient at step ``s`` (units 1/h)."""
    w = np.zeros(len(_POINTS))
    w[_POINTS.index(s)], w[_POINTS.index(0.0)] = 1.0 / s, -1.0 / s
    return w


def references(df, noise, h, t):
    """Reference derivative of every entry at one step ``h``, from forward runs alone.

    ``df``: the runs at ``_POINTS`` minus the run at ``x``, points on axis 0; ``noise``: rms
    change of an entry between two runs that differ by rounding only; ``t``: how many
    ``noise`` still count as rounding in one entry.  Returns ``(cls, kink, ref, change,
    rounding, low, high)``: the index into ``CLASSES``, whether both sides converge to
    different values, the reference, its last change with the step, its rounding error,
    and the range of the one-sided quotients."""
    def of(w):
        # noise belongs to a difference of two runs: sqrt(2) times that of one run
        return np.tensordot(w, df, 1) / h, np.linalg.norm(w) / np.sqrt(2.0) / h * noise

    def error(ref, last, before, order, tail=1.0):
        # ``tail`` times the last change, or what the change before predicts for it (the
        # last one can cancel by accident); at least the rounding error in the last
        # change, scaled to the reference where the reference is the noisier of the two
        scale = max(tail, np.linalg.norm(ref) / np.linalg.norm(last))
        change = np.maximum(np.abs(of(last)[0]), np.abs(of(before)[0]) / 2.0 ** order)
        return scale * change, of(ref)[1]

    side, quotients = [], []
    for sign in (-1.0, 1.0):
        d1, d2, d3 = (_quotient(sign * s) for s in (1.0, 0.5, 0.25))
        (e1, n1), (e2, n2) = of(d1 - d2), of(d2 - d3)
        side.append((np.abs(e2) <= MAX_RATIO * np.abs(e1) + t * (n2 + MAX_RATIO * n1),
                     of(2.0 * d3 - d2)[0], *error(2.0 * d3 - d2, d2 - d3, d1 - d2, 1)))
        quotients += [of(d)[0] for d in (d1, d2, d3)]
    (ok_l, ref_l, e_l, n_l), (ok_r, ref_r, e_r, n_r) = side
    c1, c2, c3 = ((_quotient(s) + _quotient(-s)) / 2.0 for s in (1.0, 0.5, 0.25))
    # not extrapolated: what is left of a sequence with ratio r is r / (1 - r) changes
    e_c, n_c = error(c3, c2 - c3, c1 - c2, 2, MAX_RATIO / (1.0 - MAX_RATIO))
    agree = np.abs(ref_l - ref_r) <= e_l + e_r + t * (n_l + n_r)
    pick = [ok_l & ok_r & agree, ok_l & ~ok_r, ok_r & ~ok_l]
    return (np.select(pick, [0, 1, 1], 2), ok_l & ok_r & ~agree,
            *(np.select(pick, c, 0.0) for c in (
                [of(c3)[0], ref_l, ref_r], [e_c, e_l, e_r], [n_c, n_l, n_r])),
            np.min(quotients, axis=0), np.max(quotients, axis=0))


def best_references(runs, noise, t):
    """:func:`references` at every step of ``runs`` (h -> ``df``); each entry takes the step
    with the smallest error bound.  Undecided: no step has a reference, some step shows
    a kink at ``x``, or two steps give references that differ by more than their bounds;
    then the reference and its bound are the middle and half the width of the range of
    all quotients.  Returns ``(cls, ref, bound)``."""
    out = [references(df, noise, h, t) for h, df in runs.items()]
    cls, kink, ref, change, rounding, low, high = (np.stack(a) for a in zip(*out))
    bound = np.where(cls < 2, change + t * rounding, np.inf)
    best = np.argmin(bound, axis=0)[None]
    disagree = np.max(ref - bound, axis=0) > np.min(ref + bound, axis=0)
    cls, ref, bound = (np.take_along_axis(a, best, 0)[0] for a in (cls, ref, bound))
    cls = np.where(np.any(kink, axis=0) | disagree, 2, cls)
    low, high = np.min(low, axis=0), np.max(high, axis=0)
    half = (high - low) / 2.0
    return cls, np.where(cls < 2, ref, low + half), np.where(cls < 2, bound, half)


def judge_gradient(fields, grad, x, v, steps, seed=0):
    """One verdict per window and output field; see the module docstring.

    ``fields(x)``: dict name -> float64 array with the window on axis 0.  ``grad(x, w)``:
    the gradient under test, d(sum of ``w[name] * fields(x)[name]``)/dx, a dict like ``x``.
    ``x``, ``v``: dicts of float64 arrays, window on axis 0; windows must not interact.
    ``steps``: the finite-difference steps ``h``.  Prints one ``GRADIENT_VERDICT`` line per
    row and returns the rows."""
    def run(z):
        return {k: np.asarray(a) for k, a in fields(z).items()}

    def total(a):
        return np.sum(np.reshape(a, (n_win, -1)), axis=1)

    def norm(a):
        return np.sqrt(total(np.square(a)))

    def along(z, k, w):
        g = grad(z, {**zero, k: w})
        return sum(total(np.asarray(g[i]) * np.asarray(v[i])) for i in v)

    base = run(x)
    single = [k for k, a in {**x, **base}.items() if a.dtype != np.float64]
    if single:
        raise SystemExit(f"judge_gradient needs float64; not so: {single}")
    n_win = len(next(iter(base.values())))
    zero = {k: np.zeros_like(a) for k, a in base.items()}
    runs = {k: {} for k in base}
    for h in steps:
        out = [base if s == 0.0 else run({k: x[k] + s * h * v[k] for k in x})
               for s in _POINTS]
        for k in base:
            runs[k][h] = np.stack([o[k] - base[k] for o in out])
    ulp = {k: 0.0 for k in base}
    for m in range(ULP_DRAWS):
        out = run(one_ulp(x, m))
        ulp = {k: ulp[k] + (out[k] - base[k]) ** 2 / ULP_DRAWS for k in base}
    # one share of ALPHA for every entry, and one for every projection
    n_proj = n_win * len(base) * WEIGHT_DRAWS
    t_entry = stats.t.ppf(1.0 - ALPHA / 2.0 / sum(a.size for a in base.values()), ULP_DRAWS)
    t_proj = stats.t.ppf(1.0 - ALPHA / 2.0 / n_proj, ULP_DRAWS)
    z_proj = stats.norm.ppf(1.0 - ALPHA / 2.0 / n_proj)
    chi2 = stats.chi2.ppf(ALPHA, WEIGHT_DRAWS)
    rng = np.random.default_rng(seed)
    rows = []
    for k, f0 in base.items():
        noise = np.maximum(np.sqrt(ulp[k]), np.spacing(np.abs(f0)))
        cls, ref, bound = best_references(runs[k], noise, t_entry)
        draws = [rng.standard_normal(f0.shape) for _ in range(WEIGHT_DRAWS)]
        w = [a * (cls < 2) for a in draws]
        p = np.stack([along(x, k, a) for a in w])
        r = np.abs(p - np.stack([total(a * ref) for a in w]))
        tol = z_proj * norm(bound * (cls < 2))
        far = np.zeros_like(r)      # the gradient from the middle of the undecided ranges
        if np.any(cls == 2):
            w_open = [a * (cls == 2) for a in draws]
            far = np.stack([along(x, k, a) - total(a * ref) for a in w_open])
        seen = np.sqrt(np.sum(r ** 2, 0) / chi2) + norm(bound * (cls < 2))
        hidden = np.sqrt(np.sum(far ** 2, 0) / chi2) + norm(bound * (cls == 2))
        response = norm(ref * (cls < 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            below = np.where(seen + hidden > 0.0, (seen + hidden) / response, 0.0)
        scatter = np.zeros_like(r)
        if np.any((r > tol) & (below > LIMIT)):     # how much does rounding move the gradient?
            scatter = np.sqrt(np.mean([[(along(one_ulp(x, m), k, a) - q) ** 2
                                        for a, q in zip(w, p)]
                                       for m in range(ULP_DRAWS)], axis=0))
        finite = np.isfinite(total(noise) + np.sum(p, 0) + np.sum(far, 0) + sum(
            np.sum([total(a) for a in d], 0) for d in runs[k].values()))
        moved = sum(np.sum([total(a != 0.0) for a in d], 0) for d in runs[k].values()) > 0
        for b in range(n_win):
            off = r[:, b] > tol[b]
            if not finite[b]:
                verdict, reason = WRONG, "a value is not finite"
            elif response[b] + hidden[b] <= tol[b] and not np.any(off):
                verdict, reason = NO_RESPONSE, "the field moves less than its rounding error"
            elif below[b] <= LIMIT:
                verdict, reason = RIGHT, "resolved mismatch below the limit" if np.any(off) else ""
            elif np.any(off) and not moved[b]:
                verdict, reason = NOT_DECIDABLE, "no run moves the field, but its gradient is not 0"
            elif np.any(r[:, b] > tol[b] + t_proj * scatter[:, b]):
                verdict, reason = WRONG, "the residual exceeds the tolerance"
            elif np.any(off):
                verdict, reason = NOT_DECIDABLE, "one-ulp moves of x change the gradient as much"
            elif hidden[b] > seen[b]:
                verdict, reason = NOT_DECIDABLE, f"undecided entries could hide over {LIMIT:g}"
            else:
                verdict, reason = NOT_DECIDABLE, f"too coarse to see an error of {LIMIT:g}"
            rel = 1.0 / response[b] if response[b] > 0.0 else 0.0
            d, h = runs[k][min(steps)][:, b], min(steps)
            size = np.where(cls[b] == 2, bound[b], np.abs(ref[b]))
            order = np.argsort(-np.where(cls[b] > 0, size, -1.0), axis=None)
            row = dict(
                window=b, field=k, verdict=verdict, reason=reason, response=float(response[b]),
                mismatch=float(np.sqrt(np.mean(r[:, b] ** 2)) * rel), tolerance=float(tol[b] * rel),
                error_below=float(below[b]), undecided=float(hidden[b] * rel),
                norm_share={c: float(norm(ref * (cls == i))[b] * rel)
                            for i, c in enumerate(CLASSES)},
                entries={c: int(np.sum(cls[b] == i)) for i, c in enumerate(CLASSES)},
                listed=[dict(at=[int(i) for i in np.unravel_index(j, cls[b].shape)],
                             cls=CLASSES[cls[b].flat[j]], derivative=float(ref[b].flat[j]),
                             plus_minus=float(bound[b].flat[j]),
                             left=float(-4.0 / h * d[2].flat[j]),
                             right=float(4.0 / h * d[4].flat[j]))
                        for j in order[:min(LISTED, int(np.sum(cls[b] > 0)))]])
            rows.append(row)
            print("GRADIENT_VERDICT " + json.dumps(row), flush=True)
    return rows


def exit_code(rows):
    """0: every responding field of every window RIGHT; 1: one is WRONG; 3: none is, but
    one is NOT_DECIDABLE; 4: nothing was checked.  (2 is argparse's.)"""
    verdicts = {r["verdict"] for r in rows}
    if WRONG in verdicts:
        return 1
    if NOT_DECIDABLE in verdicts:
        return 3
    return 0 if RIGHT in verdicts else EXIT_NOTHING_CHECKED
