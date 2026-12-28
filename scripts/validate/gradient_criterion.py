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
as the bound for the error of the reference.

- smooth: both sides converge to one value.  Reference: central difference at h/4,
  whose error is bounded by twice its last change (all that a ratio of 2/3 leaves).
- one-sided: only one side converges.  The switch is on the other side, so the
  derivative at ``x`` is the limit of this side.
- undecided: no step gives either, the sides converge to two values (a kink at ``x``), or
  two steps give references that differ by more than their bounds.  All that is known
  is the range of the quotients: its middle, plus or minus half its width.

Each other entry takes the step whose reference has the smallest error bound.

**2. The verdict.**  Reverse mode gives ``P(w) = <d(sum w f)/dx, v>`` for any weights
``w``.  Each field gets ``WEIGHT_DRAWS`` sets of standard normal weights.  Independent
normal weights turn any vector ``e`` into a normal number with standard deviation
``|e|``, whether ``e`` sits in all entries or in one.  So on the entries with a reference

- the residual ``r = |P(w) - sum(w reference)|`` of a right gradient stays below the
  tolerance ``T`` = norm of the last changes with the step, times a normal quantile,
  plus norm of the rounding errors, times a Student t quantile (total false-alarm
  rate ``ALPHA``);
- the error of the gradient's response is below ``sqrt(sum(r^2) / chi2) + T`` with
  confidence ``1 - ALPHA`` (for each window and field by itself).

On the undecided entries the same bound holds with the middle of the range for the
reference and the norm of the half widths for ``T``.  ``error_below`` is the sum of both
bounds over the norm of the reference.  The verdict is

- WRONG: a residual above its tolerance (entries with a reference only), or a value
  that is not finite.
- NOT_DECIDABLE: not wrong, but ``error_below`` exceeds ``LIMIT``: the undecided entries
  could hide such an error, or the differences are too coarse to see it.  Also a
  residual within the scatter of the gradient itself under one-ulp moves of ``x``, and
  a gradient that is not zero where no run moves the field (a leak, or a response
  lost in a cancellation).
- NO_RESPONSE: the field moves by no more than its tolerance; nothing was checked.
- RIGHT: ``error_below`` is at most ``LIMIT``.  One-sided and undecided entries are
  counted and listed.

The undecided entries come from forward runs alone, so a wrong gradient cannot make
itself undecided, and what it could hide in them is part of ``error_below``.  ``ALPHA``
and ``LIMIT`` are what is asked of the check.  The tolerances are measured; the steps,
the numbers of draws and the shape of the test are choices.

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
LIMIT = 0.01        # largest error, as a share of the response, that may stay unseen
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

    def error(change, ref, tail=1.0):
        # ``tail`` last changes, raised to the rounding error of the reference where
        # the reference is the noisier of the two
        scale = max(tail, np.linalg.norm(ref) / np.linalg.norm(change))
        return scale * np.abs(of(change)[0]), of(ref)[1]

    side, quotients = [], []
    for sign in (-1.0, 1.0):
        d1, d2, d3 = (_quotient(sign * s) for s in (1.0, 0.5, 0.25))
        (e1, n1), (e2, n2) = of(d1 - d2), of(d2 - d3)
        side.append((np.abs(e2) <= MAX_RATIO * np.abs(e1) + t * (n2 + MAX_RATIO * n1),
                     of(2.0 * d3 - d2)[0], *error(d2 - d3, 2.0 * d3 - d2)))
        quotients += [of(d)[0] for d in (d1, d2, d3)]
    (ok_l, ref_l, e_l, n_l), (ok_r, ref_r, e_r, n_r) = side
    c2, c3 = ((_quotient(s) + _quotient(-s)) / 2.0 for s in (0.5, 0.25))
    # not extrapolated: what is left of a sequence with ratio r is r / (1 - r) changes
    e_c, n_c = error(c2 - c3, c3, MAX_RATIO / (1.0 - MAX_RATIO))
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
    then the reference and its error are the middle and half the width of the range of
    all quotients.  Returns ``(cls, ref, change, rounding)``."""
    out = [references(df, noise, h, t) for h, df in runs.items()]
    cls, kink, ref, change, rounding, low, high = (np.stack(a) for a in zip(*out))
    bound = np.where(cls < 2, change + t * rounding, np.inf)
    best = np.argmin(bound, axis=0)[None]
    disagree = np.max(ref - bound, axis=0) > np.min(ref + bound, axis=0)
    cls, ref, change, rounding = (
        np.take_along_axis(a, best, 0)[0] for a in (cls, ref, change, rounding))
    cls = np.where(np.any(kink, axis=0) | disagree, 2, cls)
    low, high = np.min(low, axis=0), np.max(high, axis=0)
    return (cls, np.where(cls < 2, ref, low + (high - low) / 2.0),
            np.where(cls < 2, change, (high - low) / 2.0), np.where(cls < 2, rounding, 0.0))


def judge_gradient(fields, grad, x, v, steps, seed=0):
    """One verdict per window and output field; see the module docstring.

    ``fields(x)``: dict name -> float64 array with the window on axis 0.  ``grad(x, w)``:
    the gradient under test, d(sum of ``w[name] * fields(x)[name]``)/dx, a dict like ``x``.
    ``x``, ``v``: dicts of float64 arrays, window on axis 0; windows must not interact.
    ``steps``: the finite-difference steps ``h``.  Prints one ``GRADIENT_VERDICT`` line per
    row and returns the rows."""
    def run(z):
        return {k: np.asarray(a) for k, a in fields(z).items()}

    def along(z, k, w):
        g = grad(z, {**zero, k: w})
        return sum(np.sum((np.asarray(g[i]) * np.asarray(v[i])).reshape(n_win, -1), 1)
                   for i in v)

    def norm(a):
        return np.sqrt(np.sum(np.square(a).reshape(n_win, -1), 1))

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
        cls, ref, change, rounding = best_references(runs[k], noise, t_entry)
        known, open_ = cls < 2, cls == 2

        def residual(w, _ref=ref, _k=k):
            """``P(w) - sum(w ref)`` of every window for every weight vector, and ``P``."""
            p = np.stack([along(x, _k, a) for a in w])
            return p - np.stack([np.sum((a * _ref).reshape(n_win, -1), 1) for a in w]), p

        draws = [rng.standard_normal(f0.shape) for _ in range(WEIGHT_DRAWS)]
        w = [a * known for a in draws]
        r, p = residual(w)
        tol = z_proj * norm(change * known) + t_proj * norm(rounding)
        far = np.zeros_like(r)      # of the gradient from the middle of the ranges
        if np.any(open_):
            far, _ = residual([a * open_ for a in draws])
        width = norm(change * open_)
        scatter = np.zeros_like(r)
        if np.any(np.abs(r) > tol):     # does the gradient itself move that much by rounding?
            scatter = np.sqrt(np.mean([[(along(one_ulp(x, m), k, a) - q) ** 2
                                        for a, q in zip(w, p)]
                                       for m in range(ULP_DRAWS)], axis=0))
        response = norm(ref * known)
        for b in range(n_win):
            rel = 1.0 / response[b] if response[b] > 0.0 else 0.0
            seen = float((np.sqrt(np.sum(r[:, b] ** 2) / chi2) + tol[b]) * rel)
            hidden = np.sqrt(np.sum(far[:, b] ** 2) / chi2) + width[b]
            unseen = float(hidden * rel) if rel else (np.inf if hidden > 0.0 else 0.0)
            worst = np.max(np.abs(r[:, b]) - t_proj * scatter[:, b])
            moved = any(np.any(d[:, b] != 0.0) for d in runs[k].values())
            if not all(np.all(np.isfinite(a)) for a in (
                    noise[b], p[:, b], far[:, b], *(d[:, b] for d in runs[k].values()))):
                verdict, reason = WRONG, "a value is not finite"
            elif np.any(np.abs(r[:, b]) > tol[b]) and not moved:
                verdict, reason = NOT_DECIDABLE, "no run moves the field, but its gradient is not 0"
            elif worst > tol[b]:
                verdict, reason = WRONG, "the residual exceeds the tolerance"
            elif np.any(np.abs(r[:, b]) > tol[b]):
                verdict, reason = NOT_DECIDABLE, "one-ulp moves of x change the gradient as much"
            elif response[b] + hidden <= tol[b]:
                verdict, reason = NO_RESPONSE, "the field moves less than its rounding error"
            elif seen + unseen <= LIMIT:
                verdict, reason = RIGHT, ""
            elif unseen > seen:
                verdict, reason = NOT_DECIDABLE, f"undecided entries could hide over {LIMIT:g}"
            else:
                verdict, reason = NOT_DECIDABLE, f"too coarse to see an error of {LIMIT:g}"
            d, h = runs[k][min(steps)][:, b], min(steps)
            size = np.where(open_[b], change[b], np.abs(ref[b]))
            order = np.argsort(-np.where(cls[b] > 0, size, -1.0), axis=None)
            row = dict(
                window=b, field=k, verdict=verdict, reason=reason, response=float(response[b]),
                mismatch=float(np.sqrt(np.mean(r[:, b] ** 2)) * rel),
                tolerance=float(tol[b] * rel), error_below=seen + unseen, undecided=unseen,
                norm_share={c: float(norm(ref * (cls == i))[b] * rel)
                            for i, c in enumerate(CLASSES)},
                entries={c: int(np.sum(cls[b] == i)) for i, c in enumerate(CLASSES)},
                listed=[dict(at=[int(i) for i in np.unravel_index(j, cls[b].shape)],
                             cls=CLASSES[cls[b].flat[j]], derivative=float(ref[b].flat[j]),
                             plus_minus=float((change + rounding)[b].flat[j]),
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
