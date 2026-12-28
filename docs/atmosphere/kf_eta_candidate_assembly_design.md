# KF-Eta step 8: which source layer convects, as weighted complete solutions (#2280)

Status: design note, not built and not agreed; open points at the end. It covers the rows A1, A2, A3, A4, B1, B2 and C-KCHECK of
`kf_eta_remaining_switch_audit.md`; C-KPBL and C-KLCL use the same mechanism later.

## What WRF does

The search looks at source layers from the ground up, one about every 15 hPa, up to
300 hPa above the ground. At each layer it looks at, in this order:

1. Less than 50 hPa left above the layer (A2), or its condensation level (LCL) above the model
   top (A3)? Leave: no convection at all, not even a shallow cloud found lower down.
2. Is the parcel warm enough at its LCL, `m = TLCL + DTLCL + DTRH - TENV >= 0` (A1)? If not:
   next layer.
3. Lift the plume. No cloud above the mixed layer (A4): next layer. Cloud deeper than
   `CHMIN` and `ABE > 1` (B1): deep convection from here, stop. Otherwise remember its height
   as a shallow cloud and go on.
4. Nothing deep anywhere: shallow convection from the layer with the highest remembered
   cloud, the lowest such layer on a tie (B2). Its plume is computed a second time.

Every answer is yes or no, so the heating of a column jumps from one layer's solution to
another's.

## The design

**Averaged: complete solutions.** A member is one source layer with one kind of cloud (deep or
shallow). It runs its own plume, downdraft, closure and everything the wrapper does with them:
rain divided by the layer masses, the energy correction with the member's own mass flux, the
firing mask, the cloud-base mass flux at the member's own LCL. Only the wrapper's outputs are averaged,
with weights `w` whose sum is at most 1; the rest is "no convection" (zero). Averaging
earlier would be wrong: rain over layer mass is a quotient, and the energy correction is not
linear in the mass flux. A member whose closure refuses to fire counts as zero, so the mask
is `sum w_m fired_m`. Parcels, plumes and closures are not averaged: a mean of two layers would
be a solution of neither.

**Weights of layer k**, from its own plume, computed once per layer (`s` = centred C2 step):

| symbol | meaning | form |
|---|---|---|
| `t` | trigger fires (A1) | `s(m / w_T)`, `w_T` = 0.1 K |
| `r` | the search is left here (A2, A3) | from `s((ZLCL - Ztop) / w_z)`, and the 50 hPa likewise |
| `P(j,l)` | equilibrium level `j`, cloud top `l` | exists (`_top_weights`); its sum is A4 |
| `d(l)` | a cloud with top `l` is deep (B1) | `s((Z_l - ZLCL - CHMIN)/w_H) s((ABE_l - 1)/w_A)`, `w_H` = 50 m, `w_A` = 1 J/kg |
| `D`, `S` | deep, shallow | `t sum P d`, `t sum P (1 - d)`; so `D + S <= 1` |
| `h(n)` | looked at, after `n` earlier looks (C-KCHECK) | `s((p_1 - 15 hPa n - p_k)/w_p)`, 1 for `k = 1`; times the 300 hPa bound |

The deep test is made per cloud top, not on the mean top, so no quotient of small
probabilities decides anything.

**Sum over the search paths.** Whether a layer is looked at depends on how many were before
it, so looks are not independent. For a factor `g_j` per layer let `<g>` be the sum over all look
patterns of (weight of the pattern) x (product of `g_j` over the layers looked at): one recursion
over the layers with the number of earlier looks as state,

    U(n)  ->  U(n) (1 - h_j(n)) + U(n-1) h_j(n-1) g_j .

With `<g>_k` = the same sum over the patterns that look at layer k:

    deep member of k:      W_k = < (1-r_j)(1-D_j) for j < k ;  (1-r_k) D_k >_k      (the search ends at k)
    shallow, all layers:   T_s = < (1-r_j)(1-D_j) > - < (1-r_j)(1-D_j-S_j) >
    k offers the highest:  A_k = < (1-r_j)(1-D_j - S_j c_kj) for j != k ;  (1-r_k) S_k >_k
    shallow member of k:   W'_k = T_s A_k / sum_j A_j ,   0 where the sum is 0

with the cloud heights `H` and `c_kj = s((H_j - H_k)/w_H)`, so `c_kj + c_jk = 1`. For two layers
that offer a cloud `A_1 + A_2 = T_s` already; the quotient acts from three layers on. These are
sums of products of at most 32 x 20 numbers, cheap next to a plume.

**Fixed cost: the M heaviest members.** All `2 KX` weights are sorted, `T` is their sum and
`v = W_(M+1)` the first one left out. Members 1..M run with

    w_m = (W_m - v) / smooth_max_c1( sum_(i<=M) (W_i - v) / T, 0.1, 0.05 ) ,   0 where T = 0

(`smooth_max_c1` with its fixed width lies above the hard maximum, so `sum w <= T <= 1`). With at
most M members of non-zero weight, `v = 0`, the quotient is 1 and `w = W`: exact.

**What a member needs from the search.** The raw plume of its layer, before today's zeroing
of shallow fluxes, and its kind. `_post` already builds `P(j,l)` from the raw plume; it gets one more
argument, the factor `d(l)` or `1 - d(l)`, multiplies `P` with it, and takes the available energy
from these weights instead of reading the search's mean over all tops. The kind sets `ISHALL`
and the rain feedback. These weights are divided by their sum (`stable_div`, 0 where it is 0) before
`_post` forms anything from them: the member is the solution given that this cloud exists, and
its probability is in `W` alone. Today's `_post` leaves the probability of a cloud in the mass
fluxes and in the air taken from the source layer; kept there it would count twice. A deep member has
`ABE >= 1 - w_A/2` and a depth of at least `CHMIN - w_H/2` for every top it contains. The width check
must therefore refuse `w_A >= 2` J/kg: the closure divides by that energy.

## Continuity

* While a layer's own integers (`KPBL`, `KLCL`) do not change, its margins are continuous and its
  weights are C2 functions of them. `W`, `T_s`, `A` are sums of products.
* `sum A -> 0`: on every path the highest offered cloud keeps at least `2^-(K-1)` of its product, so
  `T_s / sum A` is bounded and `W'` goes to 0 with `T_s`.
* **Two cloud heights tie:** each keeps half; the weights are symmetric in the pair.
* **Members M and M+1 tie:** both have `w = 0`, so exchanging them changes nothing. Every
  member enters and leaves the list at weight 0.
* **All M+1 heaviest tie:** the sum goes to 0, the maximum bounds the quotient, and `w` goes to
  0. The result stays continuous, at the price of too little convection where the M+1
  weights agree to about 10 %. This is where the fixed cost is paid.
* Result: the choice of the source layer is continuous everywhere, and C1 where at most M members
  have weight. With more members the slope has kinks and can be steep near such a tie. The
  hard decisions inside a member (its integers, and a closure that refuses to fire, A0 and A6)
  are other rows of the audit; here they are only multiplied by its weight.

Checked with a plain prototype of these formulas: 0/1 weights give WRF's choice in all of 20,000
random tables of eight layers. Along 120 random paths through the bands with up to ten members, for
steps of 1e-3, 1e-4 and 1e-5: with all members the average of random member values changes by at
most 5e-3, 5e-4, 5e-5 and its slope by 3e-2, 3e-3, 3e-4 (C1); with the cut at M = 2 the average
changes by 3e-2, 6e-3, 6e-4 (continuous).

**How often does the cut act?** Trigger margins and cloud heights of the 117 columns of the oracle
sweep that convect (77 deep, 40 shallow; vertical wind 0 to 0.2 m/s), with the layers WRF looks at
and the deep test on the mean top: 96 have one member with weight, 11 have two, 10 three to seven. With M = 2 no column loses more than 1 % of its
convection; with M = 1 five do, one of them 52 %. In 33 of the 40 shallow columns the highest
cloud leads by more than 25 m.

#2280 records the objection that a bounded number of runs must jump. That holds for decisions
that change the later path of one plume. Members of this list do not depend on each other; only
their weights do, and a member is dropped at weight 0.

## Budgets

Each member closes its water with its own source layer (the 50 hPa that lose the air are those
its plume was mixed from) and, after the wrapper's correction, its column heat. Tendencies, rain
and rain profile are averaged with the same `w`, and both budgets are linear in them, so the
average closes to round-off for any `w`, cut or not. Test: forced weights (0.3, 0.6) on two layers;
and once with the rain of one member averaged with the other's weight, which must fail.

## Cost

Today's search evaluates KX + 2 plumes per column, whatever the column does (a masked scan). One
evaluation per layer needs KX, and the second, shallow pass disappears. Downdraft and closure run M
times. Measured (32 columns of 32 levels, fp64, one CPU node): the search is 41 % of the forward and
38 % of the gradient run time, so M = 2 costs 1.6 times today's scheme and M = 3 2.2 times
(estimate from these shares, not measured). All `2 KX` members would cost about 38 times. The raw plumes of
all layers (about 25 profiles each) are kept, as the reverse pass does today.

M is a static field, default 2.

## Width 0

All widths 0 run today's loop bit for bit. As the widths shrink the design approaches it wherever
no margin is exactly at its threshold and no two clouds are exactly equally high (a centred step
stays at 1/2 there, WRF takes one side), apart from values of an earlier layer that WRF's plume
arrays still hold above the present cloud. Test: convergence to the hard column on every
sweep column.

## Simpler designs considered

* All members, no cut: no kinks, about 38 times the cost.
* Weights `(W_m - v)^2 / W_m` instead of the quotient: no normalisation, but three members of
  0.5, 0.3 and 0.2 would keep 0.21 of the convection instead of all of it.
* One mean parcel of all layers: one closure, but no WRF solution and no hard limit.

## Order of work

1. D2, the humidity split of trigger 3, which feeds `m`: done.
2. Weights, shallow choice and cut as pure functions with unit tests: 0/1 weights give WRF's
   choice for random tables; ties; sums; correlated looks; order-2 gradients.
3. `_column` keeps every layer's plume, `_post` and the wrapper's second half run for M members, the
   outputs are averaged: A1, A2, A3, A4, B1, B2, C-KCHECK.
4. C-KPBL and C-KLCL: two neighbouring mixed-layer tops and LCL levels per layer become further
   members of the same list (up to four times the search cost).

## Open points

An adversarial review (codex, four rounds) refused the first three versions. Its findings, all checked
against the code, and what became of them:

| Finding | State |
|---|---|
| 0/0 where a search surely ends, where no cloud exists, where no member has weight | defined as 0 above; needs a gradient test |
| rain over layer mass and the energy correction are not linear | members are averaged after the wrapper; the wrapper must be split for it |
| today's `_post` keeps the cloud's probability in the mass fluxes and the source air | the member's top weights are normalised first; changes the default also with one member |
| whether a layer is looked at depends on earlier looks | path sums; prototype and a unit test exist |
| the smooth maximum of the cut must lie above the hard one and have a static width | done above |
| the closure divides by the available energy | `w_A < 2` J/kg |
| the limit of small widths fails at exact thresholds and ties | stated under "Width 0" |

Still open:

* The hard decisions inside a member stay: `KPBL` and `KLCL`, a closure that refuses to fire
  (A0, A6), and the wrapper's mask and rain routing. With them the average still jumps when a member's
  integers change.
* Where three or more members have almost equal weight, M = 2 gives too little convection and a steep
  slope. None of 117 real columns shows it; a longer sample is needed.
* The widths 0.1 K, 50 m and 1 J/kg are proposals, checked only for the number of members.
* The cost of M members is estimated from the present shares of search and closure, not measured.
