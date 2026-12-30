2026-12-28 09:25 DOES THE MODEL BEAT "NOTHING CHANGES" OVER SIX DAYS?   (written before any output)

Why: the 6-day error of the new model is 0.123 on day 1 and 0.183 on day 6 (32 held-out dates). An error that is
two thirds of its day-6 size after one day looks like a jump at the start, not like slow growth. No held-out score so
far had a persistence line.

Measured: mae.py runs the unchanged held-out scorer (code f6776a6621, same 32 dates, start states, weights, scales).
  persist          the model step returns its input: the model's own start state is the forecast of days 1..6 (CPU)
  model_oldparams  the new model with the parameters of 26 Dec (GPU), 6-day runs only
Errors are weighted mean absolute errors per variable (T, S, u, v, sea level) and lead day, weights = area x layer
thickness, so all 75 levels count by volume.

Controls, all must hold or no number is quoted:
  C1 per date and day: mean over the five variables of (error / scale) = the scorer's own daily error, to 1e-9
  C2 model_oldparams reproduces the daily errors stored in f6776a6621/oldparams/final/energy_eval.json, to 1e-6
     (separate GPU jobs)
  C3 same dates, scales and wet cells in both and in the stored score; same sums of the weights in both
  C4 in persist every day's T, S, u, v and sea level equal the start state bit for bit; in the model run they do not
     (added 09:08 after codex, before any output; mae.py stops if it fails)

Reading rule: per variable and lead day the model BEATS persistence if its mean error is lower and lower on at least
24 of 32 dates, LOSES if higher and higher on at least 24 of 32, else UNDECIDED. The same for the 6-day error.
What it would mean if it loses: with these parameters, letting the model run makes this score worse than holding its
own start state fixed. It does not bound what training could reach and does not name the cause.
Nothing about the running training changes: its rule compares models with each other.

Reviews (before any output): codex review/persist.answer: persistence is right in both functions and fair (same start
state); asked for C4 and for a weaker meaning ("cannot be the main lever" was too strong): both done 09:08. The 32 dates
are not independent (two starts are one day apart), so per variable and day the verdicts describe, they do not test;
the 6-day error over all variables is the main number.

ADDED 09:15, still before any output: the share of each variable in both scores. Reason: in the older model (eval5a, same
32 dates) currents make 88-94 % of the 6-day error, temperature and salinity together 2-4 %, because each variable is
divided by its spread over the whole ocean and all depths (4.5 K, 0.41 psu, 4.7 and 3.5 cm/s, 63 cm). For the training's
own score mae.py returns, next to the unchanged value, the value if only one variable counted (its other spreads set to
1e30). Control C5: in the model run the unchanged value equals the stored one to 1e-6. Claim to test: temperature and
salinity together make less than 5 % of the energy score's mean term, so the training can hardly see what the mixing
parameters do to them. Refuted if 5 % or more, in the model run.
The model run 30287850 (all 32 dates) had read mae.py at 09:06, after C4 was added and before the split of the energy
score: it gives the 6-day errors only. The split for the model comes from a separate run on every 8th date (4 dates).

GLM (2026-12-28 09:23, runs under way, no output looked at yet): baseline and controls sound (sea level is a model state
variable and part of C4: FIELDS = T, S, u, v, eta). Two corrections taken over:
  - d_k^2 / sum d_k^2 is the share of the SQUARED DISTANCE in the energy score's mean term, not of the score; for a small
    part it is about an upper bound of its share.
  - Claim (b) was too strong. New wording: in the energy score's mean term temperature and salinity together make less than
    5 % of the squared distance, so getting them right earns little there directly; the mixing parameters act on this score
    mainly through the currents (via density) and through the surface spectra term, which counts all five variables equally.
  - If the loss is ever changed (the user's decision): scales from the training years, not from these 32 dates; per depth
    level with a floor is GLM's choice, one number per variable leaves the deep ocean invisible.

2026-12-28 09:50 CONTROL C3 FAILED for the CPU run: 6 of 39873 ocean cells differ (bathymetry smoothing rounds differently on
CPU and GPU), weights differ by 1.0e-4, spreads by 1.0e-4. Closed by c3.py (C3b): the error of "nothing changes" on day 6
recomputed with plain numpy on the GPU run's own wet cells; PASS if within 1 % of the CPU run for every variable (written
before its first output). The comparison it must support is a factor 1.7.

2026-12-28 09:55 RESULT, CONFIRMED (C1, C2, C4 pass; C3 closed by c3.py: 0.007 %): over 32 held-out dates "nothing changes"
has a 6-day error of 0.0917, the new model (26 Dec parameters) 0.1599 (1.74 x), the 26 Dec model 0.1635 (1.78 x); the model
loses on 32 of 32 dates, in all five variables on every day. 94 % of the gap is currents. The gap is largest on day 1
(0.075) and shrinks to 0.060 on day 6. Figure persist.png.
WHERE (2 of 4 dates, where.py): the model's currents lose energy: total 0.68 (u) / 0.66 (v) of ORAS5's after one day, 0.40 /
0.32 after six; depth-mean flow 0.52 / 0.44 after one day, 0.30 / 0.20 after six. ORAS5's own energy stays within 1 %.

TEST: WHAT TAKES THE ENERGY OUT (decay.py; rule written before its output)
Same two dates, days 1-3, everything as scored but one thing: (1) no friction on the depth-mean flow (B_h_barotropic, a
fixed stabiliser of 1e14 m4/s that no training touches), (2) no other lateral friction (A_h 2.6e4 m2/s, B_h, Smagorinsky),
(3) neither, (4) no bottom drag, (5) no wind, heat or water flux.
Measure: gap = error of u and v (each divided by its spread, averaged) of the model minus that of "nothing changes", day 1.
  LATERAL FRICTION IS THE MAIN CAUSE if (3) closes at least half of the gap of day 1 on both dates and leaves at least
  0.85 of the energy of the depth-mean flow after one day; REFUTED if it closes less than a quarter; else PARTLY.
  THE DEPTH-MEAN FRICTION IS THE LARGER PART if (1) closes more of the gap than (2) on both dates.
  What (3) leaves is the error that remains without these lateral friction terms, whatever its cause.
Control: the unchanged run reproduces the scorer's errors of days 1-3 within 0.5 % (CPU, 6 cells differ).
Paper estimate: depth-mean currents 300 km across lose half their energy in about 5 h to the depth-mean friction and in
about 9 h to A_h; 500 km across in 39 h and 24 h.
(At low latitudes. A_h falls with cos(lat) and is 4 x larger at the equator, the depth-mean friction falls with cos^4(lat).)
Not a proposal: the friction is there for stability; a run without it may blow up after days.

ADDED 10:05 after GLM, before any output of decay.py. GLM: the start currents may not fit this model's depths and density; the
implicit free surface then removes their divergent part within hours, and friction may only clean up what the adjustment
leaves. So the test also records: energy of the depth-mean flow smooth over 3 and 5 cells and the finer rest; the imbalance
(rms of the sea-level change per day that the depth-integrated flow would force); and one more arm, (6) everything as scored
but started from the state that arm (3), without friction, has reached after one day: balanced in the model, energy kept.
  THE START STATE'S IMBALANCE IS A MAIN CAUSE if arm (6) keeps at least 0.2 more of its depth-mean energy over one day than
  the scored run does from ORAS5; NOT if the difference is below 0.1.

CODEX (review/decay.answer, 10:06, before any output): the switches reach the model (off = negligible, 1-4 m2/s left); still on
in arm (3): bottom drag, off-centred free surface (0.55), polar filter on the currents, vertical mixing, upwind vertical
momentum advection. Taken over: arm (7) = arm (3) with a centred free surface (0.5), one day; smoothing without the repeated
u column, smoothed + rest are not shares; closure = (E_scored - E_arm) / (E_scored - E_nothing changes) per date, same
weights; "main cause" means: most of the excess day-1 current error on these two dates, not a work budget; dates that
disagree = PARTLY; a run that is not finite = no verdict. decay_plot.py checks the control and the thresholds. Two dates do
not justify a lower friction in production.

2026-12-28 10:05 WHERE, 4 dates (where.png): energy of the model's currents relative to ORAS5's after 1 / 3 / 6 days: u 0.69 / 0.49 /
0.40, v 0.66 / 0.41 / 0.31; depth-mean flow u 0.52 / 0.35 / 0.29, v 0.44 / 0.24 / 0.19. The depth-mean error looks alike on
the four dates (rms of the mean over dates 0.77 of the rms of one date; 0.50 if unrelated): steady currents fade too.

QUESTION: IS THE COMPARISON UNFAIR TO A 1-DEGREE MODEL? (scale.py, written before its output)
The errors of model and "nothing changes" are smoothed over 3, 5 and 9 cells (both fields alike, wet cells, area x thickness
weights) before they are averaged. If the model loses only through eddies it cannot hold, it wins (ratio < 1) at 5 cells or
more. If the ratio stays above 1 at 9 cells, scale is no excuse.
RESULT 10:07 (scale.png): error of the model / error of "nothing changes" on day 6 at 1 / 3 / 5 / 9 cells: temperature 1.36 / 1.15 /
1.05 / 0.99, salinity 1.33 / 1.18 / 1.13 / 1.14, eastward current 1.48 / 1.20 / 1.06 / 1.00, northward current 1.20 / 0.98 / 0.88 / 0.81,
sea level 1.25 / 1.18 / 1.17 / 1.20. So small scales make most of the loss, but scale is no excuse: at 5 to 9 cells only the
northward current beats "nothing changes" (4 of 4 dates), salinity and sea level still lose (4 of 4 and 4 of 4 at 9 cells).
On day 1 the model wins in nothing at any scale (sea level 1.56 at 9 cells: a large-scale jump at the start).

ADDED 10:20, before any output (job held meanwhile): HOW DAYS ARE LINED UP (read off the code). The start is ORAS5's mean of day 0,
i.e. noon; the model state 24 h x k later is compared with ORAS5's mean of day k: the times fit, but (a) a snapshot is compared
with a daily mean, so short oscillations of the model count as error, and (b) model day k is driven by ERA5's mean of day
k - 1, whose middle lies 12 h before the middle of that model day. So decay.py also scores the 24-hour mean around each target
time, scores the currents and temperature of the top 14 m apart, and runs arm (8): ERA5's daily means interpolated in time
from noon to noon.
  THE SNAPSHOT MATTERS if the 24-hour mean of the scored run closes more than 10 % of the day-1 gap on both dates.
  THE WIND'S TIMING MATTERS if arm (8) lowers the error of the currents in the top 14 m by more than 5 % on days 1 and 2 on
  both dates.  Using either in training changes the score or the forcing: the user's decision.

2026-12-28 12:31 RESULT OF decay.py (job 30289039, 2 dates; control 0.001 % PASS; decay.png). CONFIRMED on these two dates:
  - Friction takes the energy: depth-mean energy kept after one day 0.48 / 0.49 as scored, 0.96 / 0.97 without lateral friction,
    0.55 / 0.56 without the depth-mean friction only, 0.74 / 0.75 without the other lateral friction only, 0.56 / 0.57 without bottom drag.
  - Friction is NOT the main cause of the day-1 current error: REFUTED (switching it all off closes 20 % / 18 % of the gap to
    "nothing changes" on day 1, 25 % / 24 % on day 2, 25 % / 23 % on day 3; limit for "main cause" was 50 %, for "refuted" 25 %).
    The depth-mean friction (11 %) and the other lateral friction (12 %) count alike. No bottom drag: 4 % worse.
  - Start imbalance as cause of the ENERGY loss: NO (0.01 / 0.00). It says nothing about the ERROR (see below).
  - Snapshot against daily mean: 9 % / 8 % of the day-1 gap, 4 % and 3 % later: NO by the rule.
  - The wind's timing: YES. ERA5's daily means interpolated in time (noon to noon) instead of lagging 12 h: errors of the top 14 m on day 1 / day 2
    lower by 15 / 18 % (u), 17 / 19 % (v), 10 / 4 % (T) on 2018-01-05 and 16 / 17 %, 14 / 15 %, 10 / 5 % on 2019-05-17; of the whole gap only 1 %,
    since the top 14 m weigh next to nothing in this score.
  My explanation "friction is why the model loses" was wrong for the error, right for the energy.
  Imbalance of the start (sea-level change the depth-integrated flow would force): 38 m/day rms at the start, 26 / 14 / 9 / 6 / 1.8 after
  0.5 / 1 / 2 / 4 / 8 h, 0.6 after a day. The model removes it at once, "nothing changes" keeps it.

QUESTION: WHAT IS THE OTHER 80 % OF THE DAY-1 ERROR? (split.py, offline on the saved fields of 4 dates; written before its output)
  H1 THE START CURRENTS DO NOT FIT THE MODEL'S DEPTHS. "Nothing changes" is scored once more, from the same start currents without
     the divergent part of their depth-integrated flow (least-energy correction, the same at all depths of a face; dry or unscored
     faces are walls). MAIN CAUSE if this alone adds at least half of the gap (E_projected - E_still) / (E_model - E_still) of
     the currents on day 1 on all 4 dates; REFUTED if less than a quarter on all 4; else PARTLY.
  H2 THE DEPTH-VARYING FLOW ADJUSTS. The model's day-1 currents are scored once more with their depth-mean part, once with their
     depth-varying part, taken from the start state instead. The part whose replacement closes more of the gap on all 4 dates is the larger one.
  Also without a rule: which latitudes, depths and cells next to the sea floor or a coast carry the gap; start and target both without the
  divergent part ("only what the model can hold").
  Controls: errors of model and "nothing changes" recomputed here equal mae.json within 0.1 %; the imbalance of the start equals decay.json's
  38.00 / 38.26 m/day within 2 % on the two common dates; after the correction it is below 0.01 m/day.

2026-12-28 12:36 RESULT OF split.py (4 dates, controls PASS): H1 REFUTED: without their divergent part (0.43-0.47 cm/s rms) the start currents are only
14 % of the gap worse on day 1 (4 of 4 dates). H2: the depth-mean flow is the larger part: taken from the start it closes 45-46 % of the day-1 gap (54-60 % on days
3 and 6), the depth-varying flow 28 % (14-17 %). In squared terms half of the model's day-1 error is depth-mean flow (0.133 of 0.264; "nothing changes" 0.009 of 0.053).
The gap is spread over all depths like the volume; 45-65 deg has 36 % of it in 18 % of the volume; cells next to a slope 19 % in 10 %.
SIDE FINDING: ORAS5 itself jumps between 2020-12-31 and 2021-01-01 in this store (start 2020-12-29: "nothing changes" 0.44 on day 3 against 0.18-0.20 on the other dates).
One of the 32 held-out dates is hit from day 3 on.

QUESTION: WHY DOES THE DEPTH-MEAN FLOW CHANGE SO FAST? Two candidates, read off the code and files:
  (a) FALSE PRESSURE FORCE over partial bottom cells: init_latlon_cgrid.py speaks of ~1e-6 m/s2 for water at rest, which balances about 1 cm/s at 45 deg.
  (b) THE WRONG SEA FLOOR: data/bathymetry/etopo_1deg.nc is ETOPO1 with stride 60 (its own history attribute): one 2-km spot per degree, not a
      cell mean; the model interpolates it, smooths it twice and cuts it at ORAS5's deepest level. ORAS5's currents follow ORAS5's depth contours.
floor_cmp.py (offline, no rule, only describes): model depth against ORAS5's own depth (mesh_mask.nc, area mean of the wet 0.25-degree points per cell);
  how strongly the start's depth-mean flow crosses the contours of f / depth of either floor.
floor.py (model runs, written before their output):
  R1 THE FALSE PRESSURE FORCE IS A MAIN CAUSE if water at rest with the horizontal mean T and S of ORAS5, placed as the real start is, without wind, heat, water and
     lateral friction, moves after one day with at least half of the day-1 gap of the currents (score's units: gap 0.177 and 0.179, so 0.09); SMALL if below 0.03; else PARTLY.
     Control: water of one temperature and salinity stays at rest (below 1e-6 of the same units).
  R2 THE SEA FLOOR MATTERS if ORAS5's own depth in the same wet cells, all else as scored, lowers the day-1 gap of the currents by at least 25 % on both dates;
     NOT if by less than 10 %; else A LITTLE. "Nothing changes" is scored again on the new floor (weights follow the depth).
     Controls: the wet cells of the surface agree within 1 %; with the ETOPO floor the same script reproduces decay.json within 0.1 %.

2026-12-28 12:46 floor_cmp.py (floor_cmp.png): model depth against ORAS5's own 1-degree mean: rms 404 m, median 102 m, more than 500 m off in 12 % of the area, more than
20 % off in 16 %; mean 46 m deeper. ORAS5's own depth varies by 298 m rms inside a cell. Single ETOPO1 spots agree with the nearest 0.25-degree ORAS5 depth (265 m rms, r 0.985): the
error comes from taking one spot per degree and smoothing, not from another map. Crossing the contours alone would change the spin of the depth-mean flow by 0.7-0.8e-6 1/s a day
on the model floor and 1.0-1.1e-6 on ORAS5's rougher floor, against 0.62-0.64e-6 of the flow itself: so in both the density has to hold the flow against the floor to about a tenth, and
this estimate does NOT say that ORAS5's floor would help. Only the model run (R2) can.
Rest water in floor.py: horizontal mean potential temperature made monotone, salinity 34.7 everywhere (stable by construction), not the mean salinity.

2026-12-28 12:52 WHY THE MODEL IS TOO DEEP ALONG THE CONTINENTAL SLOPES (read off the code and the setup log): run_omip's --r-factor-max default 0.2 calls
apply_meo_r_factor_cap (Mellor-Ezer-Oey), which DEEPENS every wet cell to at least 80 % of its deepest neighbour, over and over. From 5000 m the floor can rise by 20 % per
1-degree cell only, so slopes and shelves are dug out for about ten cells; only the cap at ORAS5's deepest level per cell limits it. The rule belongs to terrain-following
coordinates; the model has depth levels with partial bottom cells. On top: +-15 deg are smoothed 30 more times ("for stability"). Setup log of decay.py: 39867 ocean cells, 2 smoothing
passes, r_max 0.2, equatorial smoothing 30 passes, 7512 cells made shallower by the depth cap, 12078 cells snapped.
floor.py with FLOOR=oras5 replaces the depth after all of this, so it tests spot sampling, slope limit and smoothing together, not one by one.

CODEX ON floor.py (review/floor.answer, 12:48), taken over BEFORE ANY OUTPUT of the model runs:
  - R1 is a screen, not a proof of cause: read "main cause" as LARGE ENOUGH TO MATTER (0.09 or more), SMALL (below 0.03), IN BETWEEN. Only a change inside the scored run that closes
    at least half of its gap may be called a main cause.
  - R2 "NOT" means "this replacement of the floor did not help", not "the sea floor does not matter".
  - Both floors are read with the same spreads (those of the present floor), and once more (2018-01-05, day 1) in the volume that both floors have in common, with one set of weights.
  - Not isolated: vertical mixing and convection stay on in the water at rest; its first hours (1 and 4 h) show the pressure force before mixing can matter. ORAS5's depth is used where it is
    at least H_min; the depth cap and the thin-cell snap still act on it (coverage in the log).
  - Third explanation, next if neither helps: the remapped currents, density and sea level do not balance each other, also in the part without divergence.

GLM ON floor.py (12:56), taken over before any output: the rest test only excites the part of the pressure error that comes from the geometry, so SMALL does not clear the scheme for real,
sloping density; the floor test is composite (depth, water below ORAS5's deepest level, alignment with the scored cells). A slope limit of 0.2 is a rule for terrain-following coordinates
and has no place in a depth-level model (GLM; codex does not object).

QUESTION: IS THE LOSS A REPEATABLE DRIFT AFTER THE START, WITH FORECAST SKILL BENEATH IT? (drift.py, GPU, written before its output)
  The shock pattern looks alike on the four dates (0.77). 32 start dates of the training years 1993-2017 (the trainer's own sampler, seed 0) give, per cell, variable and day, the mean of
  model minus ORAS5 = DRIFT. On the 32 held-out dates (2018-2022) four forecasts are scored with the unchanged errors:
    nothing changes; the model; the model minus the drift; nothing changes + a x (change predicted by the model, minus the drift).
  a is one number per variable and day, the least-squares fit on the 32 training dates (weights of the score): it says how much of the predicted change is real. Nothing is fitted on held-out dates.
  THE DRIFT IS THE MAIN PART if subtracting it closes at least half of the 6-day gap (0.1599 - 0.0917); SMALL if less than a quarter; else PARTLY.
  THE MODEL HAS FORECAST SKILL if the fourth forecast has a lower 6-day error than "nothing changes" on average and on at least 24 of the 32 dates.
  Controls: "nothing changes" and the model reproduce persist/mae.json and model_oldparams/mae.json within 0.1 %; the drift fitted on 16 of the training dates and on the other 16 agree
  (pattern correlation of the day-1 currents above 0.8), else 32 dates are too few to call it a drift.
  This is a diagnosis. Scoring forecasts with such a correction, or training with it, changes what is scored: the user's decision.

CODEX ON drift.py (review/drift.answer, 13:07), taken over before the job started: masks and counts of each training date are used in the fits (not a held-out date's weights); a is fitted
crosswise (each half of the training dates with the drift of the other half; the same-dates value is printed beside it); one more reference, "nothing changes + mean observed change of the
training dates", because a mean increment alone could help; the correlation of the two halves is centred. "6-day error" is the mean of days 1-6, as in every score before.
ALLOWED CLAIM if the rule is met: "this forecast, corrected with training years only, beats 'nothing changes' on these held-out dates under this score and forcing". Skill of the model's own
dynamics may only be claimed if it also beats "nothing changes + mean observed change".

2026-12-28 13:08 FIRST OUTPUT OF floor.py (water at rest): after a day the false currents are 0.0005 of the score's units, 0.3 % of the day-1 gap (0.178), on both floors; the other pressure scheme
is worse from the first hour. The control "one kind of water" moves too (0.0002, limit was 1e-6): FAILED as written. Its density still depends on pressure, so it feels a small false force of the
same kind; both numbers are hundreds of times below what matters. floor_plot.py prints the rules although this control failed (changed after seeing it).

2026-12-28 13:12 HOW FAST THE CURRENTS LEAVE THE START (floor_oras5, 2018-01-05, as scored; score's units, ORAS5's own change in a day is 0.105): 0.106 after 0.5 h, 0.081, 0.117, 0.155 after 1, 2, 4 h, 0.220
after 8 h, 0.253 after 12 h, 0.299 after 24 h, 0.360 and 0.395 after 2 and 3 days. Half of the first day's change within 4 h, 85 % within 12 h: a jump to another state, not a slow drift.
Sea level moves 3.4 cm in the first half hour, 2.4 cm in a day. First date of the floor test: extra day-1 error 0.176 on ORAS5's own floor against 0.178: the floor is not the cause either.

HYPOTHESIS H4 (read off the code: oras5_ocean.day_to_fields): ORAS5's currents are averaged to 1-degree cells and then AGAIN over two cells to the cell edges where the model carries them; its density
and sea level only once. So the start currents are weaker than the ones that balance the density, and the model restores the balance within hours. For a wave of L cells (k = pi / L in both directions) the ratio
start current / balanced current of the model's own grid is (k / tan k) cos^2 k: 0.95 at 16 cells, 0.87 at 10, 0.68 at 6, 0.39 at 4. The currents the model is compared with carry the same extra averaging.
PREDICTIONS, written before any check:
  H4a (centre.py, saved fields, 4 dates) judged at the cell centres (model's edge currents averaged to the centres, ORAS5's cell means as they are, cells with four open edges) the day-1 gap of the currents falls by at
      least 25 % on all 4 dates: AVERAGING TWICE MATTERS for the comparison; NOT if by less than 10 %.
  H4b (centre.py) start currents sharpened so that their average at the centres gives back ORAS5's cell means (3 rounds of adding back the misfit) have at most half of the imbalance (38 m a day).
  H4c (spectrum.py, frictionless run after a day) the size of the depth-varying currents against ORAS5's grows with the wave number like 1 / ((k / tan k) cos^2 k), within 30 % between 6 and 12 cells.
  H4d (start.py, model runs) from the sharpened start the currents move at least 30 % less in the first 12 h, and the day-1 gap at the centres falls by at least a further 25 %, on both dates.

CODEX ON H4 (review/twice.answer, 13:14), taken over before any output of centre.py: the ratio is right in the open ocean away from the equator, by component u: ky cot ky cos^2 kx, v: kx cot kx cos^2 ky (kx, ky = pi / cells);
place_ts also fills and interpolates density, so "once" holds away from coasts. centre.py: seam edge repaired, gaps at edges and centres on the same cells, the model's own unchanged start as a second reference.
These checks can support H4, not prove it the only cause; H4b is about continuity, not pressure balance. H4d (the changed start in the model) is the decisive one. Sharpening is an experiment, not a fix: it amplifies
short waves; the clean way would be edge transports taken from the 0.25-degree currents, or a start that uses the model's own pressure, Coriolis and continuity terms.

GLM ON H4 (13:18), taken over before any output of start.py: ratio right for equal wave numbers; sharpening still leaves the start short of balance and amplifies noise; use the model's own balance. New run in start.py:
"balanced start" = the depth-varying currents that the model builds from ORAS5's density, sea level and the wind (from rest, no lateral friction, mean of hours 12-36; ORAS5's sharpened currents within 8 deg of the
equator, blended to 12 deg) + ORAS5's depth-mean flow (sharpened, free of divergence). Temperature, salinity and sea level stay ORAS5's.
  H5 THE START'S MISSING BALANCE IS A MAIN CAUSE if the balanced start lowers the day-1 gap of the currents, judged at the cell centres, by at least half on both dates; NOT if by less than a quarter. It says nothing
  about how good such a start is as a forecast: the error of the start itself at the centres is printed, and the rule for "better forecast" is the 6-variable error at the edges on days 1-3 on both dates.

2026-12-28 13:20 WHERE THIS LIVES: branch oceanbench/start-error (from the training's commit 6d8d0cc8af), worktree /work/bb1596/b381103/diffESM/wt_oceanbench, clone /work/bb1596/b381103/diffESM/oceanbench_repo,
folder scripts/validate/oceanbench_start_error (scripts/tmp is ignored by git). Runs and outputs stay here in persist27. The running training keeps its worktrees on /scratch until it has ended.

2026-12-28 13:22 RESULTS (centre.json, spectrum.png; controls PASS):
  H4c YES, and well: in the frictionless run the depth-varying open-ocean currents (mean of hours 8-24) exceed ORAS5's by 1.02 / 1.09 / 1.10 / 1.12 at 11.7 / 8.9 / 7.2 / 6.0 cells, predicted 1.04 / 1.10 / 1.10 / 1.15. The double averaging is real.
  H4a NO: judged at the cell centres the day-1 gap is 18-19 % LARGER on all 4 dates. H4b NO: the sharpened start has 1.28 x the imbalance, not half.
  So averaging twice is a real but small part (a few per cent of the current's size); it is REFUTED as a main reason for the jump. start.py (H4d, H5) still runs.
  New: in the same squares the model's depth-varying currents, averaged over hours 8-24, are nearly parallel to ORAS5's (along / size 0.95-0.98). What goes wrong on day 1 is therefore not the open ocean's depth-varying flow
  between 100 and 900 m, once free waves are averaged out.

HYPOTHESIS H6 (torque.py, saved states of the first day, written before its output): THE SEA FLOOR TEARS THE DEPTH-MEAN FLOW OFF ITS START. In ORAS5 the density holds the depth-mean flow against the floor; after averaging
flow, density and floor to 1 degree this balance is broken, so the flow's spin changes within a day.
  (a) the change of spin between hours 2 and 8 of the frictionless run equals the part from the density (run from rest) plus the part from crossing the contours of f / depth (computed from the start flow): correlation 0.8 or more;
  (b) what the two leave is at least half as large as the crossing part alone;
  (c) the change of the depth-mean flow after a day (squared, against the flow's own energy) is at least 3 times larger over the steepest quarter of the sea floor than over the flattest quarter.
  SUPPORTED if all three hold; REFUTED if (c) is below 1.5; else OPEN.

2026-12-28 13:29 RESULT OF torque.py (2018-01-05): H6 OPEN by its rule: (a) 0.37 (limit 0.8), (b) 1.42, (c) 3.6. What it shows without the hypothesis:
  share of the start's depth-mean flow still there after 1 / 4 / 12 / 24 h: as scored 0.91 / 0.84 / 0.72 / 0.59, without lateral friction 0.94 / 0.92 / 0.92 / 0.90; other depth-mean flow (energy, start = 1) after a day 0.13 and 0.16.
  In squared terms the depth-mean error after a day is 0.135 as scored and 0.077 without friction (ORAS5's own change 0.009): friction makes 43 % of it. My guess "the floor tears it off" holds only over the steepest quarter of
  the floor, which carries 62 % of the change without friction (0.29 of the flow's energy there, 0.08 over the flattest quarter).
  CODEX (review/torque.answer): the run from rest is not a pure push of the density (free surface, inertial motion, no wind), depths come from the scoring weights; so (a) could not have been decisive. "Inherent to 1 degree"
  is NOT shown; deciding test: a start that keeps the depth-mean transport in balance with density and sea level, then the same first day.
  Correction: the open-ocean squares of spectrum.py lie at 114, 258 and 596 m, i.e. 100 to 600 m, not 900 m.

budget.py (offline, describes, no rule): squared day-1 error of the currents split into depth-mean and depth-varying flow, with and without lateral friction, snapshot against the mean of hours 8-24, by region.

2026-12-28 13:36 QUESTION: FROM WHICH FORECAST DAY DOES THE MODEL BEAT "NOTHING CHANGES"? (lead.py, written before its output; describes, no rule)
  Data: the two finished one-year runs of the new model with the 26 Dec parameters (starts 2010-01-01 and 2010-07-01, 1 member), surface T, S, currents, sea level (without its mean) and T at 97 m, every day at 24 h, against ORAS5's
  daily mean of that day: the scorer's convention. Error = area-weighted mean absolute error in physical units. References: (1) the start day's ORAS5 field; (2) the start field plus the usual change since the start day (mean of
  ORAS5's 1993-2009 for the same calendar days, +-5 days); (3) the usual field of that calendar day. Only two starts, surface and 97 m only: it can show where the crossing lies, not its uncertainty, and nothing about the deep ocean.

2026-12-28 13:35 FLOOR TEST, FINAL (floor.png): R1 SMALL (false currents in water at rest 0.0005 of the score's units after a day, 0.3 % of the gap; the other pressure scheme 20 %). R2 NO: ORAS5's own floor closes 2 % / 2 % of the day-1
gap (days 2, 3: 3 / 2-3 %), without lateral friction 4 % on day 1 and 12-13 % on day 3; on the common volume of 2018-01-05 it closes nothing (-3 %, -2 %). The floor is cleared as a cause of the loss. It stays a defect of its own.

ERROR BUDGET, day 1, 2018-01-05 (budget.json; squared, score's units, so parts add up). "Nothing changes" 0.053, model as scored 0.264, extra 0.211, of which
  depth-mean flow 0.125 (59 %), depth-varying flow 0.086 (41 %: 0-100 m 0.007, 100-1000 m 0.040, below 1000 m 0.040);
  near a steep floor (step above 10 % within a cell, 31 % of the volume) 0.092 (44 %), within 10 deg of the equator (20 %) 0.046 (22 %), elsewhere (50 %) 0.072 (34 %).
  Without any lateral friction the extra is 0.167 (-21 %): depth-mean 0.065, depth-varying 0.102 (larger). Mean of hours 8-24 instead of hour 24: 0.139 as scored, 0.111 without friction (it also sits earlier, so not all of that is free waves).

HYPOTHESIS H7 (own.py on starts.npz of start.py, written before that file exists): THE 1-DEGREE PRESSURE FORCE OF ORAS5'S AVERAGED DENSITY DOES NOT GIVE ORAS5'S CURRENTS. "own" = currents the model builds from ORAS5's density,
sea level and the wind (from rest, no lateral friction, mean of hours 12-36). Measure: squared error of the depth-varying currents against ORAS5's day 1 between 25 and 65 deg, own / model as scored (both dates).
  0.6 or more on both dates: YES, the balance itself differs, so no start of the currents alone can keep them; below 0.3: NO; else PARTLY. (Outside 25-65 deg free waves are not averaged out.)

GLM ON THE DRIFT TEST (13:34): training dates are split into even and odd ones, which share slow anomalies: use blocks of years; 24 of 32 is lenient because dates are not independent: give an interval; frame a positive result as statistical.
  Taken over in drift_plot.py: interval from resampling the five held-out years. Kept: the split of the training dates only sets the share a; the held-out years 2018-2022 are untouched by it, and that is where the rule is read.

CODEX AND GLM ON H7, lead.py, budget.py (13:39, review/own.answer), before any output was read:
  H7's measure is right, but "own" is a response from rest, not a pure balance: a YES allows only "this response differs from ORAS5's currents by at least 60 % of the model's day-1 error", not "no start can work" and not
  "inherent to 1 degree"; the changed starts (H4d, H5) test that. Their common worry, free waves left in the 24-hour mean: |sin(x)/x| with x = pi 24 h / inertial period is 0.18 at 25 deg, 0 at 30, 0.12-0.22 between 35 and 60 deg,
  so at most 5 % of the waves' energy stays; checked by hand, not a reason for a false YES. GLM's remedy worth keeping: average the FORCE, not the fields (temperature, salinity and sea level mapped so that the model's pressure
  force equals the averaged fine one).
  lead.py stopped on its own guard (the store has 304 fields a day, not 301; sea level is number 300, now checked by name). The usual field uses three dates a year (5 days before, the day, 5 days after); "on every later
  listed day" replaces "for good". budget.py: sums are right; "mean of hours 8-24" = four equally weighted moments (8, 12, 16, 24 h); friction and averaging are changes to the run, not parts of the sum.

2026-12-28 13:46 FOUND WHILE READING THE BUDGET: within 10 deg of the equator the day-1 error without lateral friction (0.028, squared) is that of "nothing changes" (0.029); as scored it is 0.075. Reason in the trainer:
EQ_VISC_TRAIN multiplies A_h by 4 at the equator (1 + 3 exp(-(lat / 5 deg)^2)), so about 104,000 m2/s there. It is a stopgap of 2026-12-18 (user's choice after one of five start dates, 1999-09-27, blew up on day 8 without it), taken
before the centred Coriolis step, rivers as volume and the friction repair. Cost then: 6-day error of 16 training dates 0.1595 with, 0.1520 without. latlon_cgrid_operators.equatorial_boost_factor notes that NEMO's 1-degree
setup does the opposite (20,000 down to 1,000 m2/s at the equator; boost 0.05, width 7 deg).

QUESTION: DOES THE STOPGAP STILL HAVE A REASON, AND WHAT DOES IT COST? (equator.py, GPU, written before its output; nothing is trained, no default moves, held-out dates only for the control)
  Arms, 26 Dec parameters, new model: as trained (x 4) / no extra friction (x 1) / NEMO's shape (x 0.05, 7 deg, floor 2000 m2/s) / NEMO's shape and a tenth of the depth-mean friction (1e13 for 1e14 m4/s; screen only).
  Control: as trained on two held-out dates reproduces model_oldparams/mae.json within 0.1 %.
  E1 THE STOPGAP COSTS SKILL if without it the 6-day error of 16 training dates (1993-2017) falls by 2 % or more on average and falls on at least 13 of 16 dates.
  E2 IT IS NO LONGER NEEDED if without it all five starts (1999-09-27, 2005-10-06, 2008-11-26, 2014-03-27, 2010-01-01) stay finite for 30 days with a top speed below 3 m/s (the limit of the one-year rule). Else: still needed.
  E3 NEMO'S SHAPE IS BETTER STILL if it passes E2 and its 6-day error is 1 % or more below "no extra friction" on average and on at least 13 of 16 dates.
  A change of friction in OceanBench, and any training with it, stays the user's decision.

GLM ON THE EQUATOR TEST (13:46), before any output: NEMO's 1-degree grid is refined to about 1/3 deg in latitude at the equator, ours is 1 deg, so its low friction need not be safe here (grid Reynolds number of a 1 m/s current: 1 with
the stopgap, 4 without it, 55 at 2000 m2/s); 30 days from five starts is a screen, not a clearance; 6-day skill is not the climate of the undercurrent. Taken over as limits on what E1-E3 may claim: before any adoption the one-year runs
(existing rule) and the speed of the equatorial undercurrent against ORAS5 are needed. "NEMO's shape" stays as a bound, not as the candidate.

CODEX ON THE EQUATOR TEST (review/equator.answer, 13:47), taken over before the job started: the present friction also runs 30 days from the five starts; top speed = largest velocity component over every step; the control is enforced in
equator_plot.py (no rule is read if it fails); E2 reads "passes this screen", not "safe". Background friction at the equator in the four arms: 104,196 / 26,049 / 2,000 / 2,000 m2/s; Smagorinsky, B_h and (arms 1-3) the depth-mean
friction stay on in all of them. lead.py: the store starts on 1993-01-01, so the usual field uses 1994-2009.

2026-12-28 13:50 RESULT OF own.py (own.png, both dates, 25-65 deg, depth-varying currents, squared): "nothing changes" 0.016 / 0.010, model on day 1 0.113 / 0.107, the model's own response from rest 0.143 / 0.137.
  RULE H7: YES (1.26, 1.27): the currents that the model builds from ORAS5's averaged density, sea level and wind differ from ORAS5's currents by more than its day-1 forecast does (allowed reading: only that; see 13:39).
  Their size is right (1.06 of ORAS5's), the pattern is not (part along ORAS5's 0.84, so correlation 0.79; the start 0.97).
  CONTROL to clear: the start differs by up to 0.14 m/s between start.py (processor) and mae.py (graphics card). Expected: only at edges of the 6 cells where the two coastlines differ (known). own_where.py counts them.

HYPOTHESIS H8 (own_where.py, written before its output): THE FIRST-DAY JUMP OF THE DEPTH-VARYING CURRENTS IS THE MOVE FROM ORAS5'S STATE TO THE MODEL'S OWN BALANCE, and it sits where the sea floor is steep.
  (a) correlation, 25-65 deg, of the change (model day 1 - start) with (own - start): 0.7 or more on both dates YES, below 0.4 NO. Both contain the start, which alone gives a positive correlation; so it is also printed for each class and
      with the start's own noise removed: the same with ORAS5's day 1 in place of the start in the second factor.
  (b) the misfit of "own" near steep floors (step above 10 % within a cell) is at least 3 times that over the rest, per volume.
  own_where.py also prints (added 13:53, before it ran; describes, no rule) the same errors after smoothing over 3, 5 and 9 cells, as share of ORAS5's energy at that smoothness.

2026-12-28 14:00 HYPOTHESIS H9 (adjust.py, written before its output): THE MISFIT BETWEEN ORAS5'S AVERAGED CURRENTS AND THE MODEL'S OWN PRESSURE FORCE IS THE MAIN CAUSE OF THE FIRST-DAY LOSS. Both reviewers named this as the deciding
test (review/torque.answer point 3; GLM 13:18 and 13:39). ORAS5's temperature, salinity and sea level are changed as little as possible until the model's own pressure force, sea-level slope, advection and Coriolis force on ORAS5's
currents cancel (least squares, below 100 m, tapered to nothing within 8 deg of the equator; the model's own operators and their derivatives). The currents of the start stay as scored.
  Weights: temperature 0.1 K at the surface falling to 0.01 K over 1000 m, salinity a tenth of that number, sea level 1 cm, currents 0.5 cm/s.
  Control 1: the pressure push of the script equals the depth-varying acceleration of the model's own first step from rest (difference below 1 % rms, below 100 m).
  Control 2: the misfit falls to half or less; otherwise the test says nothing.
  H9 YES if, without lateral friction, the day-1 gap of the currents to "nothing changes" (score's edges) shrinks by at least 50 % on both dates against the same run from the unchanged start (start_J/start.json); NO if by less than 25 %.
  USABLE AS A START (separate question): with friction as scored, the 5-variable error falls on days 1, 2 and 3 on both dates, the start error of temperature, salinity and sea level included.
  Using such a start in OceanBench would change what is started and scored: the user's decision.

2026-12-28 14:05 RESULTS: own_where.py, first date: H8a 0.76 (0.71 with ORAS5's day 1 in the second factor): after one day the model has gone 67 % of the way from ORAS5's depth-varying currents to its own balance. H8b NO: the misfit per
volume is 2.1 times larger near steep floors, not 3. The control difference (0.14 m/s) sits only in the 5-6 columns that are closed in one of the two coastlines: cleared.
  NEW: smoothed over 3 cells the misfit of the model's own balance falls from 44 % to 13 % of the currents' energy (the day-1 forecast's from 35 % to 13 %). The misfit is a matter of 2 to 4 cells.
lead.py (lead.png; new model, 26 Dec parameters, starts 1 Jan and 1 Jul 2010): surface temperature beats "nothing changes" from day 2-4, T at 97 m from day 15, surface salinity from day 15-40, sea level from day 30, surface currents from
  day 20-60. Against the usual field of the calendar day: surface temperature better until about day 90-150, sea level until about day 60, surface currents only on days 1-2.

HYPOTHESIS H10 (arms "smoothed density" in adjust.py, written before its output): THE FOUR-POINT AVERAGE IN THE MODEL'S CORIOLIS FORCE makes balanced currents of 2-4 cells far too strong (factor 1 / ((k / tan k) cos^2 k): 1.1 at 10 cells,
1.5 at 6, 2.6 at 4, 6.6 at 3, no balance at all at 2). H4 had the factor right (H4c) but its cure (sharper currents) treats the wrong side. Cure: smooth the start's temperature, salinity and sea level with the weights
1/6, 2/3, 1/6 in both directions, whose factor is nearly the needed one (0.88 for 0.87 at 10 cells, 0.69 for 0.68 at 6, 0.44 for 0.39 at 4, 0.25 for 0.15 at 3). Written as an exchange between neighbours, so heat, salt and volume of the start
stay the same.
  H10 YES if, without lateral friction, the day-1 gap of the currents shrinks by at least 40 % on both dates; NO if by less than 15 %. USABLE by the same rule as H9.
Control 1 is loosened before any output from 1 % to 5 %: vertical mixing acts within the first step; the Coriolis part of that step is taken out by hand.

2026-12-28 14:08 own_where.py, both dates: RULE H8a YES (0.76, 0.76; 0.71 and 0.73 with ORAS5's day 1 in the second factor): the first-day jump of the depth-varying currents is the move from ORAS5's state to the model's own balance, two
thirds of the way in one day. RULE H8b NO (2.1, 2.1). Second date smoothed over 3 cells: misfit of the own balance 42 % -> 12 % of the energy.

2026-12-28 14:02 PARTIAL, start.py: the balanced start (H5) closes 0 % of the day-1 gap at the centres on 2018-01-05 (0.306 against 0.305) and on 2019-05-17 (0.295 / 0.295): H5 will read NOT. The scored friction removes such currents as well.
  Judged at the CELL CENTRES the run without lateral friction closes 46 % of the day-1 gap (0.218 against 0.305, "nothing changes" 0.115; 2018-01-05), at the EDGES only 20 %: without friction the edges carry noise of 2 cells that the
  average to the centres removes. So the reading of 28 Dec 10:40 "friction is refuted as the main cause" holds for the scored edges, not for the flow itself. Friction and the grid-scale misfit act together; adjust.py separates them.

CODEX ON adjust.py (review/adjust.answer, 14:01), taken over before the jobs started: depth averages use the true thickness of the open edges on both sides of the seam; the smoothing exchanges only through open edges (heat, salt and volume
of the reference layers are kept; the free-surface stretch, 1e-4, is not followed); the cost is printed for every round. A YES could come from weaker currents alone: adjust_plot.py therefore prints size, pattern correlation and error at
2-4 cells and at larger scales, and the errors at the cell centres. "Right reason" needs a higher correlation at 2-4 cells, not only a smaller size. Its advice for a lasting fix: a remapping that keeps pressure and Coriolis force consistent
first, another Coriolis average second; the smoothed start is a provisional treatment.

GLM ON H10 (14:03): "algebra error" OVERRULED: pressure difference of cell means = (sin k_x / k_x) of the true slope, four-point average = cos k_x cos k_y, so the model's balanced v is tan k_x / (k_x cos k_y) times the cell-mean current, and
the start (averaged once more in y) is k_x cot k_x cos^2 k_y of it: the formula used, confirmed by codex from the code. TAKEN OVER: for waves along one grid axis the factor is only k cot k (0.91 at 6 cells, 0.79 at 4), so the smoothing
(0.83, 0.67) is too strong for them and right for diagonal ones. Its ranking: a Coriolis average consistent with the pressure difference first, remapping second, smoothed start last.

2026-12-28 14:20 start.py, FINAL (start.png, 2 dates; control 0.0000 %): H4d NO (sharper currents move 6-7 % MORE and close 10-11 % of the day-1 gap); H5 NOT (balanced start closes 0 %, without lateral friction -14 %). By the "better forecast"
rule the sharpened start is a small gain (9, 5, 3 % of the extra error on days 1-3), the balanced start is not.
  FRICTION, CORRECTED READING: judged at the cell centres the run without lateral friction closes 46 / 57 / 62 % and 44 / 55 / 60 % of the current gap on days 1-3; at the edges, all variables, 19 / 25 / 25 % and 18 / 24 / 24 %. So lateral
  friction is the largest single cause of the lost flow; the scored edges hide it because without friction 2-cell noise grows. Damping times at 45 deg (by hand): Laplacian 26,049 m2/s: 2, 3, 4, 6, 10 cells in 0.65, 0.9, 1.3, 2.6, 6.8 days
  (x 4 at the equator: 6 cells in 0.7, 10 in 1.8 days); fourth-order 1e14 m4/s: 0.5, 0.9, 2.0, 7.9, 54 days. Same grip on 3 cells, three times less on 6, eight times less on 10. The trainer allows B_h only up to 1e13 and A_h only
  from 2.5e4 up (with the boost), so no training can find this.

ADDED TO equator.py BEFORE IT STARTED: three arms with fourth-order friction (A_h 2000 m2/s, no boost; B_h 1e14 / 3e13 m4/s; B_h 1e14 with the separate depth-mean friction down to 1e12, because B_h already acts on the whole flow), and the
current error at the cell centres.
  E4 FOURTH-ORDER FRICTION IS BETTER if the 6-day score of the 16 training dates is at least 5 % below "as trained" on average, lower on at least 13 of 16 dates, and the arm passes the 30-day screen (E2). Read for each of the three arms;
  the best one still needs held-out dates, the one-year runs and the user's yes.

2026-12-28 14:31 DRIFT TEST (drift.json, drift.png; 32 training starts 1993-2017, 32 held-out starts 2018-2022; controls PASS: 0.001 % and 0.000 % against the scorer, halves of the training dates correlate 0.92 / 0.91 for day-1 currents)
  6-day error: nothing changes 0.0917, model 0.1599, model minus mean drift 0.1378, start + average observed change 0.0932, start + a x (model - drift - start) 0.0849.
  RULE the drift is the main part of the loss: PARTLY (33 % of the gap; 32 of 32 dates better than the model, 0 better than "nothing changes").
  RULE a forecast corrected with training years beats "nothing changes": YES, 7.5 % lower (90 % interval over held-out years 7.0-7.9 %), 32 of 32 dates; also 9 % lower than "start + average observed change" on 32 of 32 dates, so the
  gain comes from the model's own predicted changes. By variable against "nothing changes": sea level 0.80, northward current 0.92, eastward 0.95, temperature 1.005, salinity 1.024 (no gain).
  Share a that came true, day 1 to 6: T 0.23-0.39, S 0.19-0.40, u 0.16-0.28, v 0.19-0.40, sea level 0.36-0.57. So 60-85 % of the change the model predicts for currents, T and S within six days is not real.
  Limits (GLM 13:34): a statistical correction, not a better model; one share per variable and day; the reference is ORAS5 itself; not a proof of skill beyond day 6.

CODEX ON THE FOURTH-ORDER ARMS (review/fourth.answer, 14:20; the job had started): the coefficient sits outside the fourth-order operator, so energy removal is not guaranteed where it varies with latitude, and its torque is unbudgeted: a thickness-
weighted form with energy and torque budgets is needed before any adoption (same class as the A_h repair of 2026-12-19). The third arm keeps 1e12 of depth-mean friction ("reduced", not "none"). Damping times hold for waves of that length
in both directions, each operator alone. E4 stays a screen; exactly 30 days are now required in equator_plot.py; before a proposal: held-out dates, year runs, spectra, transports, checkerboards.
adjust.py: CONTROL 1 FAILED (0.19 for u, 0.13 for v against a limit of 0.05): the push below 100 m does not match the model's first step well enough, so H9 (least squares) will not be read as a rule. H10 (smoothing) does not use the push.

2026-12-28 14:38 QUESTION: IS THE GAIN OF THE CORRECTED FORECAST MORE THAN DAMPING? (trivial.py, written before its output) The model damps currents, so a x (predicted change - mean drift) could just weaken each date's unusual features. References
without a model, fitted on the same 32 training starts and applied to the same 32 held-out starts, one weight per variable and day, errors and weights of the scorer:
  R1 start + c (usual field - start): usual field = mean of the same calendar day in 9 years (1993, 1996, ... 2017); R2 start + c (start smoothed over 3 x 3 cells - start); R3 both together.
  Control: "nothing changes" reproduces 0.09170 within 0.1 %.
  MORE THAN DAMPING if the best of R1-R3 has a 6-day error at least 2 % above the corrected forecast (0.08486) and is worse on at least 24 of 32 dates. Otherwise the gain may be damping, and no skill of the dynamics is claimed.
  The held-out year of a training climatology: the usual field uses 1993-2017 only; for a training start its own year is left out.
  GLM 14:36, taken over before the job started: R4 start + c (start - the day before) = the last day's observed change continued, and all three predictors together. STRICTER RULE replacing the one above: MORE THAN DAMPING only if the best
  reference reaches less than half of the corrected forecast's gain over "nothing changes" (stays above 0.0883) and is worse on at least 24 of 32 dates. Reporting: always as "model with a correction learned from 1993-2017", never as the
  model itself; temperature and salinity show no gain; the correction keeps only 16-57 % of the predicted change. Open: start + c (model - start) without the drift (needs the model's fields; at the next GPU run).

2026-12-28 15:10 DAMPING CHECK (trivial.json; control 0.004 % PASS). 6-day error: nothing changes 0.0917, towards the usual field 0.0894, towards the smoothed start 0.0912, last day's change continued 0.0914, all three 0.0889, corrected
forecast 0.0849. RULE MORE THAN DAMPING: YES (the best reference reaches 41 % of the gain and is worse on 32 of 32 dates). By variable, corrected / best simple: sea level 0.80 / 0.97, v 0.92 / 0.96, u 0.95 / 0.98: real skill of the model;
temperature 1.005 / 0.975 and salinity 1.024 / 0.938 (last day's change continued): there the model adds nothing and the simple method is better.

SMOOTHED START (adjust_0, adjust_8), day-1 current gap at the edges without lateral friction: 0.1418 -> 0.0746 (47 %) and 0.1458 -> 0.0796 (45 %); days 2, 3: 44 / 42 %, 40 / 37 %. RULE H10: YES. Least-squares density: 39 / 38 % (H9 not read, control 1
failed). With the present friction the smoothed start gains 12 / 11 % on day 1, 2 % on day 2 and nothing on day 3: RULE USABLE: NO as long as the friction stays. Smoothed start and no lateral friction together: the 5-variable extra error falls
from 0.076 to 0.037 on day 1 and from 0.074 to 0.037 on day 3 (half), but the top speed grows to 3.1-3.4 m/s by day 3.

FRICTION TEST, FIRST DATE (1993-05-31): as trained 0.1406; no extra friction at the equator 0.1338, top speed 2.3 m/s; NEMO's shape NOT FINITE within six days; with less depth-mean friction 345 m/s; fourth-order 1e14 0.1292 but 5.4 m/s.
So weak friction fails in some places. QUESTION (hot.py, processor, describes, no rule): where do the largest speeds sit in the first six days, and what is special there (latitude, depth, bottom cell, coast, layer thickness, ice)?

2026-12-28 15:22 adjust_plot.py, both dates (adjust.png). RULE H10 YES (47, 45 %); H9 PARTLY (39, 38 %; control 1 failed, not read); USABLE with the present friction: smoothed NO, least squares YES but by 0.1 % on day 3.
  Right reason: at 2-4 cells the pattern correlation with ORAS5 rises from 0.79 to 0.85 and the size falls from 1.22 to 1.04 (no lateral friction, 2018-01-05). At the cell centres, both sides averaged alike, day-1 error: nothing changes
  0.100 / 0.092, as scored 0.234 / 0.227, no lateral friction 0.170, smoothed start and no lateral friction 0.130 / 0.127: 77 / 74 % of the gap closed.
FRICTION TEST, second date (1994-01-09): as trained 0.1428, no extra friction 0.1360, NEMO's shape 0.1312 (3.8 m/s), fourth-order 1e14 0.1312 (2.1 m/s), fourth-order 1e14 with little separate depth-mean friction 0.1256 (1.9 m/s, -12 %).
  So the runaway of 1993-05-31 belongs to that date or season.

PLAN: full.py (GPU, about 1.5 GPU-hours) for ONE final setup (friction that passes the screen + smoothed start), 32 training starts and the 32 held-out starts: score as it is and with the learned correction (drift, share, and the three
model-free predictors in one regression; GLM's ablation without the drift). The friction is chosen on training dates only. Rules, before any output:
  F1 THE NEW SETUP IS BETTER if its 6-day error on the held-out starts is at least 10 % below 0.1599 and lower on at least 28 of 32 dates.
  F2 THE CORRECTED NEW SETUP IS BETTER if, with the same kind of correction (drift + share), its 6-day error is below 0.0849 on average and on at least 24 of 32 dates; the version with the simple predictors is reported beside it.
  Then the one-year runs (rule of dec27/prereg.txt). Adoption and training stay the user's decision.

CODEX ON full.py (review/full.answer, 15:26), taken over before any run: the control compares every day and variable; parameters given twice are refused; 16 FRESH start dates of 2018-2022 (seed 1, more than a week from the 32 official ones,
never looked at) are scored with both setups and both corrections, all coefficients fixed beforehand, because the 32 official held-out dates have already informed the smoothing. Wording: these are hindcasts driven by ERA5; even a YES of F1
leaves the uncorrected model behind "nothing changes". To report beside F1 and F2: "nothing changes", simple predictors only, both ablations, every day and variable, top speeds, the interval over years.

2026-12-28 15:40 TRAINING: epoch 5 of 8 saved, loss 0.99132 (26 Dec at epoch 5: 0.99197), 0 updates skipped, 23 of 49 gradient draws refused (dec27/loss.png).
FRICTION TEST, nine training dates (interim): 6-day error as trained 0.1465, no extra friction 0.1394, NEMO's shape 0.1337 (3 to 50 m/s), fourth-order 1e14 0.1342, fourth-order 3e13 0.1309, fourth-order 1e14 with little separate depth-mean
  friction 0.1285 (-12 %; top speed 1.8-2.7 m/s on seven dates, 5.5 and 7.1 m/s on two). Nothing changes 0.0823.
READ OFF THE CODE: time stepping is not a source of growing internal waves: T and S are advected with the updated velocities (state_new.u + barotropic correction), i.e. forward-backward.
hot.py, first arm to hour 72: 1.7 m/s at 1000 m depth at 6N 120E after two days (ORAS5's start: 0.03 m/s), 1.3 m/s at 2500 m at 6.5N 121E after three. ORAS5 has 10.1 degC in the Sulu Sea and 4.0-5.6 degC in the Celebes Sea at 1000-1600 m; the ridge
  between them lies inside the model cell at 5.5N 120.5E, which therefore holds a mixture (7.5 degC at 1000 m) and is open to both sides down to 1100 m. close_false_openings() joins two sides that are connected at ANY level, so a submerged ridge
  (connected near the surface, closed at depth) is not closed. Candidate defect of the passages; whether the runaway starts there is open.

2026-12-28 15:50 THE RUNAWAY (hot.py, first arm; spot.py): u at 0.5N 130.5E and v at the equator at 130E, among the islands NW of New Guinea, only in the top 15 m (1 m: -5.35 m/s, 13 m: -1.64, 25 m: -0.73; ORAS5 -1.1), grows by the same factor
  1.26 (1.26, 1.26, 1.31) every 12 h from day 3 to 6: an instability with an e-folding time of 2.2 days, not a pressure-driven strait. The Sulu Sea overflow (1.6-1.7 m/s at 2700 m) stays bounded.
  Scaling: f = 1.3e-6 1/s there, so the Coriolis terms alone cannot grow at 5.3e-6 1/s.
SUSPECT (read off the code): OceanBench uses ke_gradient_scheme = "centered" (square of the mean) with the al81 vorticity flux. The model's own notes: known Hollingsworth-Kallberg instability, "hollingsworth" strongly recommended (NEMO's default nn_dynkeg=1),
  and the NEMO-like recipes use it. The energy identity of the C-grid needs the mean of squares ("c2") or its corrected form.
feed.py (processor), rule before its output: restart from the saved state of hour 144, 12 h more, one change at a time. The runaway is FED BY THE ENERGY GRADIENT FORM if with "hollingsworth" or "c2" the surface speed at 0.5N 130.5E falls (factor < 1.0)
  while it keeps growing as it is (factor > 1.1). FRICTION ONLY HIDES IT if the present friction also makes it fall.
FOUND IN THE CODE 15:50 (before feed.py's output): momentum_advection = "vector_invariant" goes with the ADVECTIVE vertical term w du/dz. The default vertical_momentum_scheme = "upwind_perturbation" is the FLUX form -d/dz(w u'), which differs by
  u' dw/dz = -u' div_h(v): an extra source +u' x (horizontal divergence). It amplifies any current on diverging water (equatorial upwelling, coasts), linear in u, i.e. exponential growth at the rate of the divergence; it conserves neither momentum
  nor energy. The model's notes (#1226) measured the same mismatch against NEMO and added "nemo_advective" (the matching form), but the default stayed. feed.py tests it alone and together with the two energy-gradient forms; same rule:
  FED BY THE VERTICAL FORM if the surface speed at 0.5N 130.5E falls with it (factor < 1.0) while it grows as it is (> 1.1).
BASINS (basins.py, demo passes): 2760 faces (3942 of 4.7 million face levels, 0.08 %) of the model join basins that ORAS5's own mask keeps apart at that depth; largest: Sulu/Celebes 5N 120E (286-1451 m, 7.4 against 10.8 degC), Ryukyu ridge,
  Laurentian channel, Woodlark, Mentawai. basin_walls.npz holds the repaired walls. Not the cause of the runaway at 0.5N 131E.

2026-12-28 15:55 CODEX (review/vertform.answer) AND GLM ON THE CLAIM: holds, sign confirmed. Corrections: the closed column of the vertical term alone still sums to zero (what is wrong is the sum with the vector-invariant horizontal form; energy is not
  conserved); under z-star -dw/dz includes the stretching of the layers; "hollingsworth" does not restore the energy identity with al81 exactly, "c2" is the standard partner; the centred "nemo_advective" with a forward-Euler step is formally
  unstable and loses the upwind diffusion. Therefore a third variant: the present upwind faces, minus u x (flux form of 1) = -w du/dz, upwind ("matching form, upwind"); stable for w dt/h < 1, same masks, zero for a uniform current.
FRICTION TEST, 16 TRAINING DATES COMPLETE: 6-day error as trained 0.1491, no extra friction 0.1417 (-5.0 %, better on 16 of 16), fourth-order 1e14 0.1363 (-8.6 %, 16), 3e13 0.1327 (-11.0 %, 16), 1e14 with little separate depth-mean friction 0.1305
  (-12.5 %, 16), NEMO's shape not finite on one date; nothing changes 0.0841. 30-day screens are running.
remedy.py (GPU, about 1.2 h): one change at a time, four dates of six days (two run away: 1993-05-31 and the fifth; two calm) and 30 days from the five starts. RULES before its output:
  M1 THE VERTICAL FORM CAUSES THE RUNAWAY if with weak friction and the matching form the top speed stays below 3 m/s on all four dates and in all five 30-day runs, while without it at least one run exceeds 3 m/s.
  M2 THE MATCHING FORM COSTS NO SKILL if the 6-day error over the four dates is not more than 0.5 % above the same friction without it.
  M3 THE ENERGY GRADIENT FORM MATTERS if "mean of squares" or "corrected" lowers the top speed below 3 m/s where the matching vertical form alone does not, or lowers the 6-day error by at least 1 %.

2026-12-28 16:00 WHAT PRODUCTION USES (origin/main: scripts/cluster/omip_nemo/orca1_faithful_card.sbatch, _mpas_orca1faithtint_d30.sbatch, _fesom_orca1faithtint_d30.sbatch): vertical momentum "nemo_advective" (user-adopted, "prod since trp_vadv_d30",
  5-6 Oct) and energy gradient "hollingsworth" (user 28 Sep), Laplacian friction 20,000 with NEMO's equatorial minimum, no Smagorinsky, no-slip sides, dt 150 s with RK3. OceanBench's lat-lon setup still runs on the old defaults "upwind_perturbation" and
  "centered" with dt 1800 s and forward Euler; so do the lat-lon and MPAS defaults on main (state.py, mpas_config.py). No issue names the mismatch.
remedy.py also runs the production forms with weak friction, and NEMO's friction shape with the two corrected forms.
2026-12-28 16:05 remedy_cpu.sbatch: the same test on ordinary nodes, one case per job, 6 days from 1993-05-31 and 15 days from 1999-09-27 (the start that blew up on day 8 in December without the extra friction; today on the GPU: no extra friction not finite
  on day 15, NEMO's shape on day 6, fourth-order 1e14 on day 10, 3e13 on day 8). Cases: no extra friction and weak friction, each with the matching vertical form alone and with the corrected energy gradient.
  Same rule M1 (< 3 m/s) for these two starts; the full rule needs the GPU job.

2026-12-28 16:10 FRICTION TEST FINAL (equator.png; control 0.0000 % PASS; stopped after 16 dates and 2 of 5 long starts because every weaker variant had failed): E1 YES (the 4 x friction at the equator costs 5.0 %, 16 of 16); E2 NO (without it 19 and 13 m/s
  in 30 days); E3 NO; E4 NO for all three fourth-order variants (8.6, 11.0, 12.5 % lower error on 16 of 16 dates, but 50-140 m/s after 7-14 days).
THE BUDGET AT THE SPOT (feed.py, model's own split; 0.5N 130.5E, surface, u = -5.35 m/s, m/s per day): vertical transport of momentum -13.97 (accelerates), pressure + energy gradient +2.46, vorticity +0.56, friction +0.55, wind -0.27, sum -10.67.
  With "nemo_advective" the same term is +0.25 and the sum +3.56 (brakes). Known-answer column: a uniform 1 m/s changes by +2.0e-5 and -5.0e-6 m/s2 with the present form, by exactly 0 with the matching upwind form.
  The neighbours u 129.5E and v 0N 130E are also pushed along by the present term (-2.4, -1.3 m/s per day) and not by the matching one (0.03, 0.02); there the pressure + energy gradient still accelerates (-6.7, -5.9).
SIZE OF THE EXTRA TERM WORLDWIDE (extra.py, extra.png; forecasts with the present friction, four dates): growth rate u' x D/u' = horizontal divergence, top 50 m: up to 0.1-0.4 per day in western boundary currents and near the equator (95 % of the cells within
  5 deg: below 0.09 per day), 0.02-0.05 elsewhere; net energy put in 0.05-0.13 mW/m2 worldwide, 0.4-1.0 within 5 deg of the equator, 1-3 mW/m2 in absolute value. So it is a local defect; with strong friction its effect on the score is small.

2026-12-28 16:20 feed.py, 12 h more from the state of hour 144, surface u at 0.5N 130.5E (start -5.35 m/s): as it is -5.75 (factor 1.08); matching vertical form alone -2.41 (0.45). The extra term computed by hand from the state, u x divergence, is -14.7 m/s
  per day there (divergence 2.75 per day) and equals the difference of the two forms in the model's own budget (-13.97 against +0.25). The rule asked for a factor above 1.1 without the change; it is 1.08, so feed.py's rule is NOT met by the letter
  (the runaway is saturating on day 7). The deciding test is remedy_cpu / remedy.py, which start before the runaway (GLM asks for the same).

2026-12-28 16:37 feed.py COMPLETE (feed.png), surface u at 0.5N 130.5E after 12 h more (start -5.35): as it is -5.75; matching vertical form, centred -2.41, upwind -2.36; both + corrected energy gradient -2.47 / -2.42, + mean of squares -2.15; energy
  gradient alone: corrected -5.26, mean of squares -5.62; flow-dependent friction -4.71; friction 26,000 -5.47, with 4 x at the equator -4.03. By the letter of the rule NO (as it is 1.076, the rule asked for 1.1); in substance every case with the matching
  vertical form falls by more than half, no other change does. The form of the energy gradient hardly matters here.
remedy_cpu.py, first date (1993-05-31, 6 days), top speed and 6-day error: no extra friction 6-day 0.13381, 2.30 m/s -> matching form 0.13374, 1.61 (+ corrected energy gradient 0.13374, 1.56); weak friction 0.12424, 5.54 m/s -> matching form 0.12409,
  1.68 m/s, u at the bad spot -1.25 (ORAS5 -1.1). The fastest point is now the deep passage at 6N 120E (1000 m), a false connection of the Sulu and Celebes Seas (basins.py).

2026-12-28 16:39 THE POLAR FILTER (read off the code and the resolved settings): use_polar_filter = True, cutoff 60 deg, polar_filter_max_wave_speed = 300 m/s, safety 0.85, applied to u and v at every step of 1800 s (tracers and sea level: off). It keeps zonal
  wavenumbers up to 0.85 sqrt(3) R cos(lat) / (300 x 1800) = 17.4 cos(lat): 8.7 waves around the globe at 60 deg, 5.9 at 70, 3.0 at 80. All shorter waves of the currents (wavelengths below 41, 61, 120 cells) are removed. 300 m/s is the external gravity
  wave, which our implicit free surface does not limit; the fastest explicit waves (internal, about 3 m/s) would allow more than 180 waves up to 80 deg, i.e. nothing to remove. No issue names it.
polar.py (existing forecasts, describes): error by latitude and what is left of the zonal scales after a day. remedy.py gets two arms without the filter (alone, and with weak friction + matching forms). RULE before output:
  P1 THE FILTER COSTS SKILL if without it (friction and forms as trained) the 6-day error of the four dates is at least 2 % lower and lower on all four; it may go if the five 30-day runs stay below 3 m/s.
The cases "as trained" and "weak friction" are dropped from the GPU list: equator.json has them (same code, dates and starts).
2026-12-28 16:40 polar.py (polar.png; four held-out dates, forecasts with the present settings): poleward of 60 deg 11 % of the extra error (day 1 and day 6) on 7 % of the scored volume; sea level 35-38 % of its extra error. Energy of u left after a day / ORAS5, zonal
  wavelengths > 36, 36-12, 12-6, 6-3, 3-2 cells: 61-75 S 0.60, 0.00, 0.00, 0.00, 0.03; 61-75 N 0.06, 0.01, 0.00, 0.00, 0.01 (ORAS5 1.0-1.2): the filter erases the currents there. 40-59 S 0.87, 0.67, 0.52, 0.47, 1.79; 40-59 N 0.91, 0.87, 0.65, 0.65,
  2.00: friction takes the middle scales, and at 2-3 cells the model has twice ORAS5's energy (grid noise). 35-60 S holds 38 % of the extra error on day 1.
  The two cases without the filter also run on ordinary nodes (remedy_cpu trained_nofilter, weak_both_nofilter).
2026-12-28 16:42 CODEX ON THE FILTER (review/filter.answer): HOLDS WITH A CORRECTION. The cap is as stated (8 waves just poleward of 60 deg, 3 at 78 and 80); the implicit surface removes the external-wave limit; Laplacian at 80 deg 0.69 (Euler limit 2), scaled
  biharmonic 0.02, GM/Redi 0.036, advection Courant 0.093 per m/s (0.28 at 3 m/s). Not proven: that nothing breaks without it (the filter's own guarantee is for RK3, we run forward Euler). Its recommendation: no external-wave filtering with an implicit surface,
  after a stability test. That test is remedy_cpu trained_nofilter and weak_both_nofilter (30296531, 30296532; rule P1 above).
2026-12-28 16:57 remedy_cpu nofric_match (30295194), 15 days from 1999-09-27, no extra equatorial friction WITH the matching vertical form: top speed 2.06 m/s on day 1, 1.62-1.66 later, finite, highest point 2.5S 119E at level 21; the same without it (equator.json): above
  3 m/s from day 5, 7.1 on day 7, 11.3 on day 8.
Repair on main's code: branch fix/ocean-vertical-momentum-form (worktree wt_vertmom), new option "upwind_advective" for the lat-lon and MPAS oceans, default NOT moved. Codex (review/vm1.answer): sign, masks, boundaries correct; two points: (1) three-stage momentum
  integrator hands only the first stage's depth mean to the free surface: existing design for every term, left; (2) direct calls skipped the refusals: guard + test added. GLM: CLEAN. 79 tests pass; with the old form put back 7 of the new ones fail.
2026-12-28 17:07 remedy_cpu, 15 days from 1999-09-27 (top speed on days 1, 6, 11, 15): no extra friction + matching form + corrected energy gradient 1.91, 1.58, 1.68, 1.74; WEAK FRICTION + MATCHING FORM 2.07, 1.83, 1.78, 1.85 m/s (highest at 0.5N 130.5E, surface: the old
  bad spot, now bounded). Without the matching form weak friction reached 4.7 on day 6, 126 on day 9, non-finite on day 10 (equator.json).
2026-12-28 17:10 (before output) THE GPU JOB 30295073 now runs, on one card: remedy.py with three cases (weak + matching form; as trained + matching form; no extra friction + matching form) on four dates and five 30-day starts, and beside it (partners.sh) the FINAL
  SETUP "weak": no extra equatorial friction, A_h 2e3, B_h 1e14 (depth mean 1e12), matching vertical form (upwind), smoothed start in the score: full.py (rules F1, F2 above) and one-year runs from 2010-01-01 and 2010-07-01 with the 26 Dec parameters otherwise.
  YEAR RULE: stable if both runs finish 365 days with the daily surface currents below 3 m/s. On ordinary nodes: the case without the polar filter on all four dates (P1) and weak friction with the two production forms (centred) on four dates + 15 days.
  "weak + corrected form + no filter", 1993-05-31: 6-day error 0.12344 against 0.12410 with the filter (0.5 % lower), top 1.68 m/s; "as trained, no polar filter" 0.13827.
2026-12-28 17:13 remedy_cpu weak_both (30295197), 15 days from 1999-09-27, weak friction + matching form + corrected energy gradient: 1.94, 1.80, 1.78, 1.83 m/s on days 1, 6, 11, 15. ALL FOUR 15-DAY CASES WITH THE MATCHING FORM ARE CALM; the energy gradient makes no difference.
2026-12-28 17:22 GPU job 30295073 started (remedy.py + partners.sh on one card). End-to-end check first failed on a name clash in full.py (30296958), fixed before the GPU job started; repeated as 30297371.
2026-12-28 17:22 vertmom/energy_probe2.py (energy.png): KINETIC ENERGY CREATED BY ADVECTION AS A WHOLE, jet along the equator over spreading water, no friction, share of the gross work. Flux form: lat-lon 0.576, 0.559, 0.540 (15, 7.5, 3.75 deg), MPAS 0.537, 0.554, 0.559, 0.560 (levels
  2-5): does not shrink with the grid. Matching form: 0.0044, 0.0012, 0.0003 and 0.042, 0.011, 0.0027, 0.0007: second order. (energy_probe.py used random noise, where the source averages out; not used.)
2026-12-28 17:29 draft PR 3268 (branch fix/ocean-vertical-momentum-form, a7c3286416): option "upwind_advective" on both grids, default not moved. Codex CLEAN on that commit; GLM CLEAN on the change, last look pending (rate limit). vertmom/suite.sbatch: ocean tests as is (asis) and with
  the default name running the matching form (moved), to see what the default move would change.
2026-12-28 17:34 weak friction with the two PRODUCTION forms (centred nemo_advective + hollingsworth; 30297099), 1993-05-31: 6-day error 0.12424, top 3.10 m/s in the deep passage 6N 120E (upwind variant: 0.12409, 1.95): with forward Euler and 1800 s the centred form is noisier.
2026-12-28 17:38 WITHOUT THE POLAR FILTER, 15 days from 1999-09-27: as trained 2.16, 1.85, 2.38, 2.47 m/s; weak + matching form + corrected gradient 1.94, 1.81, 2.12, 2.16 m/s. Stable; the filter is not needed at 1800 s in these two cases. 6-day error on 1993-05-31: as trained 0.14058 ->
  0.13827 (-1.6 %), weak 0.12410 -> 0.12344 (-0.5 %). P1 (2 % on all four dates) waits for the other three dates (30297098).
2026-12-28 17:37 GLM: CLEAN on the coupled energy test. PR 3268 at a7c3286416 is validated by both; it waits for the owner's word on the default.
2026-12-28 17:54 four runs on one card were too slow for the two-hour limit (95 s per 6-day forecast instead of about 40; the one-year runs save only at the end). full.py was stopped inside 30295073 after 3 of 32 training dates (folder full_weak_stopped) and submitted as its own GPU job, same setup and
  rules. The stability test and the two one-year runs go on in 30295073.
2026-12-28 17:57 (before the scores of the four training dates are complete) CHOICE OF THE FINAL SETUP for the held-out job 30298325: it reads setup_final.json when it starts. Two candidates, both without extra equatorial friction, with the matching form and little separate depth-mean friction:
  "weak" (A_h 2e3, B_h 1e14) and "nemo shape" (A_h as trained, 26,050, reduced to 5 % at the equator over 7 deg, the shape of the OMIP production cards). RULE: the one with the lower mean 6-day error on the four TRAINING dates, if its 15-day run from 1999-09-27 stays below 3 m/s; within
  0.5 % of each other "nemo shape" is taken, because it is the shape already in use. The held-out dates play no part in the choice.
  Polar filter, as trained: 6-day error without it -1.6, -1.6, -1.2 % on the first three dates: P1 (2 %) will not be met.
2026-12-28 18:12
  P1 COMPLETE (30297098), as trained without the polar filter on the four training dates: 0.13827, 0.14469, 0.14106, 0.14876 against 0.14058, 0.14709, 0.14280, 0.15048: -1.6, -1.6, -1.2, -1.1 %. RULE P1 (2 % on every date): NO. Small but the same sign on all four.
  Matching form alone, friction as trained (30295073): 0.14052, 0.14705, 0.14277: the score does not change (-0.03 %); what changes is that weaker friction becomes possible.
  full.py: the 16 fresh dates now also run the new setup from the start as it is (not smoothed), to separate the benefit of the smoothed start. Added before any output of 30298325.
2026-12-28 18:31
  ONE-YEAR RUNS "weak" (30295073): both finished 365 days (score: year_score.py, NAME=weak). 30-day starts so far (matching form): 1999-09-27 as trained at most 2.03, no extra friction 2.06 m/s; 2005-10-06 weak 1.71, as trained 1.57, no extra friction 1.63; all falling to 1.35-1.6.
  FOUR TRAINING DATES, mean 6-day error, matching form: weak 0.12700, as trained 0.14519, no extra friction 0.13784, NEMO's friction shape (with the hollingsworth gradient) 0.12693; nothing changes 0.08151. weak and NEMO's shape within 0.5 %: by the rule of 17:57 NEMO'S SHAPE is the final setup, if its
  15-day run stays below 3 m/s. setup_final.json = setup_nemo.json (exactly the tested case: boost 0.05 over 7 deg, hollingsworth, depth mean 1e12, matching form). Its two one-year runs and five 30-day starts are submitted (year.sbatch nemo); same rules (below 3 m/s, 365 days).
  RULE M2 (weak + matching at most 0.5 % above weak without it): YES, 0.12700 against 0.12718 (-0.1 %).
2026-12-28 18:52
  remedy.py COMPLETE (30295073). RULE M1 (the vertical form causes the runaway): YES. With the matching form all four 6-day dates and all fifteen 30-day runs (starts 1999-09-27, 2005-10-06, 2008-11-26, 2014-03-27, 2010-01-01; weak, as trained, no extra friction) stay at 2.1 m/s or less and end at 1.35-1.6;
  without it weak friction and no extra friction exceed 3 m/s from both starts tried. RULE M2 (no skill cost): YES (-0.1 %). RULE M3 (the energy gradient matters): NO (no difference in speed or score). Weak friction with the two production forms (centred), 15 days: 2.49 m/s at most, calm; 6-day error 0.12715 (upwind 0.12700).
  ONE YEAR, weak friction + matching form (year_weak.png): 365 days from both starts, daily surface currents at most 1.84 and 2.47 m/s: YEAR RULE of 17:10 YES. Kinetic energy 10-30 deg / ORAS5 (days 30-59, 211-240, 336-365): 1.10, 0.93, 0.92 and 1.03, 1.01, 1.00 (present setup 1.02, 0.87, 0.82 and
  0.97, 0.91, 0.94). Temperatures within 0.03 K of the present setup. By the letter of the older rule (dec27/prereg.txt) the global surface error may not exceed the reference: -0.33 / -0.33 and -0.21 / -0.19 K, missed by 0.02 K or less.
2026-12-28 19:03
  FINAL SETUP CONFIRMED (30297171): NEMO's friction shape + matching form + hollingsworth, 15 days from 1999-09-27: 1.95, 1.76, 1.90, 1.93 m/s on days 1, 6, 11, 15 (old form with this shape: non-finite on day 6). Rule of 17:57 met; setup_final.json stays. Open: its one-year runs and 30-day starts (30298950) and
  the held-out score (30298325), both waiting for a graphics slot.
2026-12-28 19:22
  (before output) LIMITS FOR A NEW TRAINING, only prepared, needs the owner's yes: the present lower limit of A_h (2.5e4) was set on 18 Dec because weaker friction blew up, i.e. by the vertical form. Tested now with NEMO's shape + matching form + hollingsworth + depth mean 1e12: the weakest corner a
  training could reach, A_h 5e3 or 1e4 with B_h 1e9 and C_smag 0.05: 6-day error on the four training dates, 15 days from 1999-09-27, 2005-10-06, 2008-11-26. RULE: the lowest A_h whose runs all stay below 3 m/s becomes the proposed lower limit.
2026-12-28 19:36 WHAT THE DEFAULT MOVE CHANGES (vertmom/suite.sbatch, 21,800 tests; the 84 differing ones rerun undisturbed on both versions, recheck_*.log). As is: 83 pass, 1 expected failure. With the matching form as default 32 differ: 20 refuse only because the trial copy had uncommitted files,
  6 are PR 3268's own old-against-new comparisons, 6 are real: (1) test_ab2_scope::test_active_front_channel_stays_finite, a strict expected failure ("KNOWN DEFECT of the DEFAULT Coriolis operators ... max|u| 74 m/s at step 500 and NaN by 600 ... kinetic energy is created, not converted"), now PASSES;
  (2-4) test_pgf_tiers strong wind over a seamount, stored top speed 24.988 -> 2.557 m/s (adcroft) and 21.62 -> 2.57 (smc03), flat bottom 2.465 -> 1.301; (5-6) two bit-level pins computed with the default form (test_orca2_record_free_imports, test_orca2_config_selector_effects).
2026-12-28 20:06
  The three CPU jobs for the friction limit (30299586-88) could not start before tomorrow morning and kept the short tests from being tried: cancelled by me. The same two cases (weakest corner, A_h 5e3 and 1e4) now run in the waiting one-year job 30298950 (more_arms.txt; time limit 1:50): 30 days from five
  starts each, 6-day error on one date. RULE unchanged: the lowest A_h whose runs all stay below 3 m/s becomes the proposed lower limit.
  IN-PLACE REPAIR prepared on the local branch fix/ocean-vertical-momentum-default (/scratch/b/b381103/wt_main_check): the default keeps its name and follows the horizontal form, in the explicit term and in the adaptive-implicit stage; no extra option. Not pushed; needs the owner's yes (RULE 3).
2026-12-28 20:10 FRONT CHANNEL of test_ab2_scope (vertmom/front.py, 1000 steps of 1800 s, top speed). Default Coriolis: old vertical form 1.06, 3.3, 7.9, 17.4, 71.5 m/s at steps 100-500, stopped at step 548; corrected form 1.06, 3.0, 6.6, 11.1, 15.7 ... 35.1 at step 1000. Energy-conserving Coriolis: 0.586 with both forms.
  So the corrected form does NOT cure this case, it only delays it: the known defect of the default Coriolis operators on 22.5-degree rows stays (estimate, not measured: its error is second order in the row spacing, about 500 times smaller at 1 degree). The "expected failure" turned into a pass only because the test asked for finite values;
  in the in-place branch it now asks for less than 1 m/s and stays an expected failure. My hint at 19:36 that the vertical form explains this test was wrong.
2026-12-28 20:14 ADDED to the waiting one-year job (remedy.py, day 6 of 1993-05-31): depth mean of each momentum term. Reason: with --adaptive-implicit-vertadv (used by the OMIP production cards) the vertical-advection stage runs after the barotropic solve and removes its own depth-mean change
  (_keep_depth_mean, commit 60f5b0fc5a: "the dropped coupling is small", no number given), so the depth-mean current never gets the depth mean of -w du/dz, which NEMO passes to dynspg_ts. Here the explicit path keeps it, so its size can be read off. Report only; not part of any rule.
2026-12-28 20:28 IN-PLACE REPAIR, first test run (30300175, inplace_30300175/): 552 passed; 30 failed: 17 also fail with the unchanged default (ORCA2 decks missing on Levante etc.), 7 refuse because of uncommitted files, 1 lost its worker (memory), 5 are the known stored values (3 wind-driven speeds, 2 bit-level pins).
  The adaptive-implicit stage in advective form changed no further test. Mutants: explicit lat-lon 4, explicit MPAS 3, implicit stage 1, implicit solve 1 failing test(s) as wanted; "stage depth mean" was NOT caught, because both schemes that the old test compared now treat the depth mean alike:
  that test now compares with a step without the stage.
2026-12-28 20:45
  OWNER'S ANSWER "1" (to the question of 19:05): YES, stop the running training and start a new one with the corrected vertical term and the production friction, with new limits for the trainable friction; about 25 GPU-hours; start only if the held-out 6-day error is at least 10 % lower and the one-year runs stay stable.
  Done now: training chain 30276976-81 cancelled (dependents first). Saved state kept: 6d8d0cc8af/train, 6 history rows = 6 epochs (35-40), epoch 41 was the seventh, checkpoint of 18:49; epoch 41 had 3 of 4 updates and is lost. It can be resumed exactly from the checkpoint (dec27/train.sbatch) if the checks fail.
  NOT covered by the answer, so not in the new training: smoothed start, polar filter off, any other loss, dates, winds or sea floor; the default on main.
2026-12-28 20:47 The 30-day starts and the limit cases inside 30298950 did not run: remedy.py inherited OWB_ENS* from the one-year probes and the trainer refused (remedy_long_nemo_refused/run.log). The two one-year runs of that job go on.
  The limit cases now run as six CPU jobs (limit_cpu.sbatch: one start, 15 days, plus the 6-day error of 1993-05-31 and the depth means): A_h 5e3 and 1e4 from 1999-09-27, 2005-10-06, 2008-11-26. RULE unchanged: the lowest A_h whose runs all stay below 3 m/s becomes the lower limit of the new training
  (B_h and C_smag at their lower limits in both cases); if both fail, 2.5e4 stays.
  IN-PLACE REPAIR: Codex found one real defect (the Courant number of the implicit split must count the incoming water in the advective form), fixed in 7cff3abebb with its counterexample as a test; GLM CLEAN. Clean-tree run of 15c87dcfe4 (30300434): 566 passed, 17 failed, all 17 also with the unchanged default; five mutants all caught.
2026-12-28 21:14 ONE-YEAR RUNS OF THE FINAL SETUP: both starts 365 days (30298950, 1138 and 1154 s); score job 30300932 waits for a processor. The three 1e4 limit jobs are held (mine): they are only needed if A_h 5e3 fails.
  IN-PLACE REPAIR, Codex second and third look: the implicit stage lost the depth mean of -w du/dz (fixed for the default scheme, ae4cdd7fbc; same gap in nemo_advective = OMIP production cards, marked KNOWN DEFECT, to be measured and put to the owner); with implicit_unsplit the stage is skipped and the term silently lost:
  now refused for every scheme (9a19050cce). Test run of 7cff3abebb: 568 passed, 17 failed as before.
2026-12-28 21:39
  ONE-YEAR SCORE OF THE FINAL SETUP (30300932, year_nemo.png): 365 days from both starts, daily surface currents at most 1.83 and 2.47 m/s (rule: below 3): YES. Kinetic energy 10-30 deg / ORAS5 1.03, 0.87, 0.83 and 0.97, 0.92, 0.94 (present 1.02, 0.87, 0.82 and 0.97, 0.91, 0.94; "weak" 1.10, 0.93, 0.92 and 1.03, 1.01, 1.00).
  Temperatures as in the present setup within 0.02 K. LAUNCH CONDITION 3 of dec28/prereg.txt: met.
2026-12-28 22:05 HELD-OUT SCORE OF THE FINAL SETUP (30298325, full_weak/full.json, setup name in the file: nemo shape)
  32 held-out dates, 6-day error, 26 Dec parameters: present setup 0.15994, final setup 0.13981 = 12.6 % lower, 32 of 32 dates: RULE F1 YES. "Nothing changes" 0.09170.
  With the learned correction (drift and share from 32 other starts): 0.08486 -> 0.08262, 32 of 32 dates: RULE F2 YES; 9.9 % better than "nothing changes" (before 7.5 %). With the three model-free predictors added 0.07795 (they alone 0.08892).
  16 fresh dates: present 0.15837, final setup 0.13863, final setup WITHOUT the smoothed start 0.13851 = 12.5 % lower, 16 of 16: LAUNCH CONDITIONS 1 AND 2 of dec28/prereg.txt: met. The smoothed start brings nothing on the 6-day mean.
  By variable against "nothing changes" (final setup as it is): T 2.22, S 2.41, u 1.66, v 1.42, sea level 1.43; corrected: T 1.03, S 1.04, u 0.93, v 0.89, sea level 0.80.
2026-12-28 22:18 SMOOTHED START AND CURRENTS NEAR THE EQUATOR (full.json fresh dates; bands.py, bands.png, 30302728)
  16 fresh dates, mean of 6 days, error / spread: T present 0.00765, new setup 0.00735 without and 0.00925 with the smoothed start; S 0.00929, 0.00912, 0.01246. So the worse T and S of the new setup in final_weak.png come from the smoothed start alone; the training does not smooth.
  Currents within 5 deg of the equator (GLM's question: bounded, or better?): BETTER. 4 held-out dates, all levels, error |du|+|dv| on days 1, 3, 6: nothing changes 1.96, 4.68, 5.88 cm/s; present 3.60, 5.49, 6.13; new 1.27, 3.07, 3.68: here the model alone beats "nothing changes" for the first time.
  One-year runs, surface kinetic energy 0-5 deg / ORAS5 0.80, 0.72 -> 0.96, 0.83; 5-10 deg 0.52, 0.50 -> 0.60, 0.59; error of the yearly mean current 0-5 deg 14.8, 15.1 -> 12.3, 12.4 cm/s. Poleward of 10 deg unchanged. The eastward countercurrent at 5-9 N stays too weak (6 against 22 cm/s).
2026-12-28 22:30 FRICTION LIMIT (30300646-48, remedy_cpu_limit5e3_*/remedy.json)
  A_h 5e3, B_h 1e9, C_smag 0.05, final setup, 15 days: largest velocity component over all steps 2.52 (1999-09-27), 2.46 (2005-10-06), 2.51 m/s (2008-11-26), day 15 2.24, 2.04, 2.01: LIMIT RULE: 5e3 is the new lower limit. The three 1e4 runs were cancelled (not needed).
  1993-05-31, 6 days: error 0.11943, at most 2.46 m/s. All eight parameters at their lowest values (GLM's question): 30302736, waiting; not a launch condition.
  DEPTH MEAN of the vertical term on day 6 of 1993-05-31 (u, rms, m/s per day): 0.0030 global, 0.0068 within 10 deg, 0.0003-0.0004 poleward; wind stress on the depth mean 0.0099, 0.0113, 0.0084-0.0100. 99.9 % of the faces below 0.0042, largest 0.31 at 6.5 N 121.5 E.
  So the implicit stage of nemo_advective (OMIP production cards) withholds from the depth-mean current a push of 3-5 % of the wind's poleward of 10 deg and 60 % (rms, from few faces) within 10 deg.
2026-12-28 22:32 GLM's second look at the training: the run with ALL EIGHT parameters at their lowest values must pass before the launch. Moved from the CPU (30302736, cancelled) to a graphics processor, five starts of 15 days (the four training dates and 2010-01-01), both corners.
  PASS = every step of all ten runs below 3 m/s. If the all-lowest corner fails and the friction-only corner passes: launch, because 32 updates of at most 0.05 cannot reach it (A_h could fall to 8e3 at most), and say so.
2026-12-28 23:01 LAUNCH OF THE NEW TRAINING (dec28), commit abd92b3274 of oceanbench/corrected-form
  GLM's second look asked for four things: (1) year gate 2.5 m/s against corner runs at 2.52: misread, the gate is 3 m/s; (2) wait for the run with all eight parameters at their lowest values: OVERRULED, that corner cannot be reached: the rates of the 32 updates add up to 0.8 in optimizer space, so A_h stays above 1.3e4,
  A_v above 4.5e-5, drag above 0.0015, background speed above 0.014; the run goes on beside the training (30304250; the first one, 30303069, was killed at 150 GB); (3) a stability run in the middle of the training: not needed for the same reason; (4) the start lies inside the limits: checked, A_h 2.72e4.
  Test of the scoring scripts on old results: heldout.py flags the old setup in its control (+14.4 %), score.py gives "new model, 26 Dec parameters: PASS".
2026-12-28 23:11 DEFAULT CHANGE READY (branch fix/ocean-vertical-momentum-default, e03e3553e5, pushed, no pull request): Codex CLEAN (fifth look), GLM CLEAN; its check that a periodic start stays periodic to the last bit with, without and skipping the stage: YES (30304373). Not merged: needs the owner's yes.
2026-12-28 23:52 OWNER'S ANSWER "1" (23:43) to: may I make the corrected term the default on main for the lat-lon and MPAS oceans? YES.
  Pull request 3268 now carries it (final commit 99d7ffffba = e03e3553e5 + main 7ad3e4483f merged in, no conflict, no ocean file changed there + changelog and one note). Codex CLEAN (ninth look), GLM CLEAN.
  Tests on the merged code in parallel parts: 110 passed + 1 expected failure (vertical term), 209 passed + 1 failed (stored values), 176 passed + 5 failed (cards); all six failures also fail on main (list of 28 Dec). Undoing each part of the change is caught.
  The training of dec28 started at 23:40 (30304251); the model setup in its log equals setup_nemo.json.
  Which OMIP cards change: the three production cards (tripole orca1_faithful_card, _fesom_orca1faithtint_d30, _mpas_orca1faithtint_d30) name nemo_advective and stay; all other cards in scripts/cluster/omip_nemo name no scheme and change, also run_standard_faithful_1deg.sbatch (the standard of 25 Aug 2026).
  I had told the owner only "the OMIP production setups stay as they are"; the August card is named in the changelog, in docs/dev-notes/OMIP_faithful.md and in the closing message.
  Coupled, driver and OMIP tests on the merged code (188 files in four parallel parts): 1336, 774 and 1224 passed; every failure also fails on the unchanged main 7ad3e4483f (missing mpi4jax, cube core refuses moisture, missing mesh script, 20 replay tests).
2026-12-29 00:15 MERGED: pull request 3268 is on main (bfa96a04d2, 2026-12-29 00:14:51): the default vertical momentum term of the lat-lon C-grid and MPAS oceans is -w du/dz next to vector-invariant terms.
2026-12-29 01:02 OWNER SAID YES ("1", 2026-12-29 00:20) to: may I fix this for the tripole production card too (the depth mean of the vertical momentum term, NEMO form with the implicit stage). Pull request 3286 (draft), branch fix/ocean-nemo-vertical-depth-mean, commit a7e7c772f9; work folder ../nemomean (rules in prereg.txt).
  Change: with the stage, du_dt keeps the depth mean of -w du/dz also for nemo_advective (one condition in _bc_vertical_momentum_advection). WENO momentum with that pair is refused (it would still lose the part; nobody uses it).
  Reviews: Codex five looks (one code defect: a direct call of the tendency function bypassed the refusal, fixed; ten stale comments), CLEAN on a7e7c772f9. GLM: asked for the whole-profile check on a stepped sea floor, the bit-for-bit check and a month on the real mesh; first two done, wants the merge to wait for day 30.
  Tests: 643 passed, 16 failed, all known on main; undoing the hand-over makes 4 tests fail, undoing the refusal 1. Bit for bit (30306346): eight other pairings identical to main over three steps, the two changed ones differ (2.3e-4 m/s).
  NEMO does it this way: stp2d.f90 order wzv, dyn_keg/dyn_zad, depth average into Ue_rhs, dyn_spg_ts (docs/ocean/fidelity/testcases/nemo_testcases_l1_vortex_smt_round3_barotropic_owner_receipt.md, read off the compiled source).
  The production card itself cannot run on this machine (input files on the other one): the check builds the model from the card's own flags on the real eORCA1 mesh; run 30306440 (3 GPUs, 30 days, explicit / old / new) waits for a GPU slot.
2026-12-29 01:30 removed my own folders of failed trials (full_weak_stopped, remedy_gpu_all5e3_oom, three smoke folders; no results in them). remedy_long_nemo_refused stays, its log is cited above.
2026-12-29 01:56 LOWEST-FRICTION CORNER of the new training limits (30304250, all eight parameters at their lowest values, "all weakest 5e3"): five 15-day starts, largest currents below. PASS = all below 3 m/s.
    15 DAYS 1999-09-27 NEMO's friction shape, all weakest 5e3 15 days, top speed [2.18, 2.4, 2.37, 2.34] at ['u', 87, 119, 0] 1525 s
    15 DAYS 2005-10-06 NEMO's friction shape, all weakest 5e3 15 days, top speed [1.65, 1.95, 2.19, 1.91] at ['v', 97, 119, 43] 1975 s
    15 DAYS 2008-11-26 NEMO's friction shape, all weakest 5e3 15 days, top speed [1.55, 1.99, 2.25, 1.9] at ['v', 97, 119, 44] 2415 s
    15 DAYS 2014-03-27 NEMO's friction shape, all weakest 5e3 15 days, top speed [1.51, 1.96, 2.21, 2.17] at ['v', 95, 126, 12] 2849 s
    15 DAYS 2010-01-01 NEMO's friction shape, all weakest 5e3 15 days, top speed [1.59, 1.95, 2.31, 1.91] at ['v', 97, 119, 43] 3276 s
  The job had finished its work (REMEDY_DONE) when the time limit ended it.
2026-12-29 02:23 TRAINING 30304251 START-UP CHECK PASSED: gradient confirmed for 4 of 4 samples (reverse mode against finite differences 0.01 %, 0.5 %, 0.5 % and, after one refused noise draw with 3.2 %, 0.3 %); rule was at least 2 of 4. First sample of epoch 35: loss 1.0020.
  TRIPOLE CHECK (../nemomean): CPU runs to hour 12 for all three arms: distance of the depth-mean current to the reference old 2.0e-4 / 1.6e-4 m/s, new 3.8e-7 / 3.7e-7 (u / v). The change sits along the Gulf Stream, Kuroshio and the Antarctic Circumpolar Current. 30-day run waits for a GPU.
2026-12-29 02:34 SIDE FINDINGS FILED: issue 3293 (run_omip.py --grid latlon ignores --sw-penetration / --water-type) and a second one on the convection switch (adiabatic stability needs sigmoid_sharpness 1e7 or more; no setup on main bf01c9b13b combines adiabatic with the smooth switch, so the default of 1e6 harms no run and the planned question to the owner is dropped).
  Not filed: polar filter (needed for stability, #939; without it the 6-day error is only 1.1-1.6 % lower, rule P1 NO); false passages (OceanBench coastline, branch only); ORAS5 jump on 2021-01-01 and the day alignment of the ERA5 winds (data notes, above).
2026-12-29 03:40 TRAINING 30304251, EPOCH 35 (1 of 8) DONE 03:38: loss 0.99971 (27 Dec 0.99991, 26 Dec 0.99993), 4 of 4 updates, none skipped; friction A_h 27220 -> 26366 (27 Dec: 27156). Errors on day 6 on the four training dates against epoch 35 of the 27 Dec training (volume means over all depths; nearly the same parameters, so this is the new physics): u -14.8 %, v -7.9 %, T -5.1 %, S -2.6 %, sea level -0.7 %.
  TRIPOLE 30-DAY RUN started 03:34 on one GPU for all three arms (30309315): 48 steps in 30 s, i.e. about 3 h for 17280 steps. At hour 8 its largest currents equal the CPU runs' to 10 digits.
2026-12-29 06:20 TRAINING 30304251, EPOCH 36 (2 of 8) DONE 05:47: loss 0.99643 (27 Dec 0.99904, 26 Dec 0.99910), 8 of 8 updates so far, none skipped, 6 of 17 noise draws refused; A_h 26366 -> 23526: its gradient is ten times that of the earlier trainings (0.044 against 0.004). On the common scale (22 Dec) 0.95356 -> 0.95055; the earlier trainings ended at 0.99096 (22 Dec) and 1.00538 (26 Dec). Day-6 errors on the training dates, epoch 36 against 35: T -1.3 %, S -1.1 %, u -1.2 %, v -0.7 %, sea level -0.7 %. Figure ../dec28/loss.png (loss.py, loss.sbatch).
  HELD-OUT SCORE OF THE START PARAMETERS in the new model (30304254, 32 dates): common scale 0.94567 (22 Dec trained 0.99181, 26 Dec trained 1.00662), 6-day error 0.14001 (0.16493, 0.16349). First 20 dates of the 26 Dec parameters in the new model: 0.94218 and 0.14043 against 0.95311 and 0.14058 of the start parameters on the same dates.
2026-12-29 06:36 MERGED: pull request 3286 is on main (fc2ef7fb70, 2026-12-29 06:35:42): the tripole production card now hands the depth mean of the vertical momentum term to the barotropic solver. 30-day run on the real mesh (../nemomean/prereg.txt, run30/tripole.png): both rules PASS; largest current 2.771 m/s (before 2.779, reference 2.771); distance to the reference on day 30 134 times smaller; the change is 15 % of the depth-mean current within 10 degrees of the equator, 2 % elsewhere. Codex and GLM CLEAN on a7e7c772f9. Tripole production runs made from now on differ from older ones, mainly near the equator.
2026-12-29 09:07 HELD-OUT CONTROL RUN DONE (30304255, 06:46): the 26 Dec parameters in the new model on the 32 dates: common scale 0.93449, own scale 0.98107, 6-day error 0.13983. CONTROL RULE PASS: the patched run gave 0.13981 (+0.01 %, limit 0.5 %).
  Same 32 dates, start parameters in the new model: 0.94567, 0.99268, 0.14001. These are the numbers the new parameters must beat (own scale below 0.98107, 6-day error at most 0.5 % above 0.13983).
  TRAINING at 08:49: epoch 37, 2 of 4 updates done, third update has six refused draws (limit 8). Over the first ten updates the training needed 20 draws, the 27 Dec training 26 for its first ten: refusals are not more frequent than before.
2026-12-29 11:43 TRAINING, EPOCH 37 (3 of 8) DONE: loss 0.98949 (27 Dec 0.99683, 26 Dec 0.99696 at the same epoch; they ended at 0.98946 after epoch 40, stopped by hand, and 0.98911 after epoch 42). 12 of 12 updates, none skipped. A_h 23526 -> 19733. Day-6 errors on the training dates, epoch 37 against 35: T -3.2 %, S -2.7 %, u -2.9 %, v -1.7 %, sea level -1.8 %.
  The first job (30304251) hit its 12 h limit at 11:40 in the last update of epoch 38; the three finished updates of that epoch are lost and repeated (about 1.5 GPU-hours). 30304252 continued at 11:41 from the checkpoint of epoch 37.
2026-12-29 16:51 TRAINING, EPOCHS 38 AND 39 (5 of 8) DONE: loss 0.98189 and 0.97681 (27 Dec 0.99391, 0.99132; 26 Dec 0.99435, 0.99197). 20 of 20 updates, none skipped. A_h 19733 -> 16907 -> 15289, its gradient falling (0.031 -> 0.012); K_v 1.13e-5, A_v 3.6e-4, drag 0.00188. Day-6 errors on the training dates, epoch 39 against 35: T -6.0 %, S -5.2 %, u -4.9 %, v -2.8 %, sea level -3.2 %.
2026-12-29 23:59 GM/REDI HEAT LEAK (issue 3409, reported by the session [levante-PRs]): eddy mixing with slope scheme "centered" loses about 43 W/m2 over topography on the tripole grid. NOT USED HERE: this training runs "triads" (run_omip default, and the model refuses other schemes with our face walls), for which that session reports about +0.1 W/m2; start states are ORAS5. The tripole check of PR 3286 used nemo_iso_lap. The repair (draft 3419) changes "triads" slightly: note its size when the trainer moves to main.
2026-12-29 23:59 TRAINING, EPOCHS 40 AND 41 (7 of 8) DONE: loss 0.97430 and 0.97262 (26 Dec 0.99030, 0.98938). 27 of 28 updates, one skipped (limit 8). A_h 14657 -> 14299, its gradient 0.009. Second job (30304252) hit its 12 h limit at 23:41 in epoch 42; 30304253 repeats that epoch and waits for a GPU slot (limit of running GPU jobs shared with my other sessions).
2026-12-30 00:19 GM/REDI, NUMBERS FROM [levante-PRs] (their run of our commit abd92b3274 with and without draft 3419, triads, one forced day; not repeated here): temperature rms difference 6.3e-5 K (largest 0.24 K, 35 of 2.4 million cells above 0.01 K), salinity 1.8e-5 g/kg, about 0.1 % of the day's own change. False heating without forcing +0.272 W/m2, 0.000 with the repair (replaces the +0.1 quoted above); probably the +0.23 W/m2 drift noted for the trainer, not proven. Over a year 0.272 W/m2 is 8.6e6 J/m2, about 6e-4 K over a 3700 m column: too small for the scores and the year rule. The training keeps its commit.
2026-12-30 00:40 PULL REQUEST 3419 IS ON MAIN (e1d73651dc, 2026-12-30 00:40): GM/Redi "triads" no longer adds +0.27 W/m2 of false heat. This training and all its scores stay on abd92b3274. When the trainer moves to a newer main, redo the baseline there; do not mix scores from before and after.
2026-12-30 06:46 TRAINING COMPLETE (8 of 8 epochs): last epoch loss 0.97196 (own scale; start 0.99971). 31 of 32 updates accepted, 1 skipped (limit 8): the training counts under prereg.txt. Final A_h 14221, B_h 1.673e9, C_smag 0.0785, K_h 2005, A_v 4.51e-4, K_v 1.066e-5, drag 0.00179, background 0.0287. Scoring uses the last parameters, not the running average (A_h 24117, still near the start). Held-out scores and one-year runs follow in the queue.
2026-12-30 10:07 ONE-YEAR RUNS OF THE NEW PARAMETERS (30304257, 30304260): YEAR RULE PASS for both starts. 365 days each, top speed 1.95 and 2.47 m/s (limit 3), kinetic energy 10-30 degrees 1.06/0.90/0.87 and 1.00/0.95/0.96 of ORAS5. Summer 30-60 degrees: surface -0.11 K (N) and +0.07 K (S), 97 m -0.18 and -0.51 K (limit 1 K); global surface -0.32 and -0.19 K (26 Dec training -1.14 and -1.20 K). The new model with the 26 Dec parameters gives nearly the same (global surface -0.33 and -0.20 K; kinetic energy 1.03/0.87/0.83 and 0.97/0.92/0.94): the gain over the 26 Dec training comes from the model changes, not from the new parameter values. Still open: the 32 held-out dates (30304256 waits for a GPU slot).
2026-12-30 10:25 SNAPSHOTS UNTRAINED / START / TRAINED (dec28/snap, jobs 30339171-73, 30339176; same model abd92b3274, CPU, one 10-day run each from 2019-07-06 and 2020-12-29). Untrained = the model's default parameters. Day-6 rms error, trained against untrained: 97 m temperature -28.2 / -12.7 %, sea level -16.4 / -6.5 %, surface current -13.5 / -5.9 %, SURFACE TEMPERATURE +23.2 / +11.1 % (worse; 0.366 to 0.451 K, 0.441 to 0.490 K). Trained against the start values of this training: 97 m -5.0 / -1.5 %, sea level -4.5 / -0.8 %, current -4.7 / -2.0 %, surface temperature +5.9 / +3.9 %. The loss averages over the volume, so the surface layer weighs little. Two dates only, illustration, not a score. Seen in lead.png: all errors, also of the kept start field, jump at the forecast day valid 2021-01-01; being checked (check.py, 30340862).
2026-12-30 10:40 SNAPSHOT CHECKS (dec28/snap/check.py, 30340862). Surface temperature, day 6, trained against untrained: 91 % of the rise in squared error in July 2019 lies north of 30 N (warm bias 60-90 N +0.41 to +1.06 K, 30-60 N -0.13 to +0.27 K); December 2020: 41 % south of 60 S, 29 % 60-30 S, 23 % north of 60 N. Not only ice-covered water: without cells colder than -1 C the error still rises 20 and 7 %. REFERENCE DATA: ORAS5 (our store) jumps between two days at 2006-01-03, 2010-01-01, 2015-01-01 and 2021-01-01 (97 m temperature 0.51-0.56 K rms instead of 0.13), and hardly changes at 2018-01-01 (0.024 K). Only days around New Year looked at; all days: seams.py (30341292).
2026-12-30 10:43 POLAR FILTER ON MAIN CREATES HEAT (reported by [levante-PRs], their numbers, not repeated here): the lat-lon filter mixes values stored below the sea floor into the water poleward of 60 degrees; from the ORAS5 start +248,000 W/m2 in the first step, about +8,600 W/m2 in the mean of day 1, salt +7.4 kg/m2 per day. NOT IN OUR RUNS, checked: the trainer sets the filter off for T, S and sea level at all five commits (5749e8e3cd, 67f67cea76, 6d8d0cc8af, f6776a6621, abd92b3274), and every recorded run_config.json (12 folders) says so; it stays on for momentum. BLOCKS THE MOVE TO MAIN: the option to switch it off for T, S and sea level is not on main. Wait for their repair or bring the option along, then redo the baselines.
2026-12-30 10:44 BREAKS IN THE ORAS5 STORE, ALL DAYS 1999-2022 (dec28/snap/seams.py, 30341292; 97 m temperature, day-to-day rms, median 0.148 K): five jumps, 2002-01-04 (0.530 K), 2006-01-03 (0.515), 2010-01-01 (0.507), 2015-01-01 (0.564), 2021-01-01 (0.551); one near repeat, 2018-01-01 (0.024). Of the 32 held-out windows only 2020-12-29 crosses one; none of the four training windows does. The agreed 32-date score stays; the final report also shows it without 2020-12-29.
2026-12-30 10:58 BRANCH-ONLY OCEAN REPAIRS (list sent to [levante-PRs] on their request; from git log and a search of main 8465ca39c4, nothing run). Needed before the trainer moves to main: lateral tracer diffusion (7f240cbf67, ad80341581, f518d235fa; they port it; +270 W/m2 on main by their number) and the polar filter (c0f6846116, 2afd47714c; ours keeps the content but still feeds values stored below the sea floor into the Fourier filter; off in our runs). Also missing on main: implicit bottom drag band (5df4c95677), traced drag gates (d715fcb251), v-face latitude at band cuts (9916156fb7), polar filter in the JRA55/CORE2 scan blocks (e92ba245c6, only after the filter repair), A_h inside div/curl (eadf41adc7 and others, moves a default), KPP seabed search (5917ee3944), ocean Large-Yeager widths (3d703098c1, 111915bb78), face walls (86ab03a705 and others).
2026-12-30 13:09 HELD-OUT VERDICT (30304256, 30304259; 32 dates, 2018-2022): ALL RULES PASS. RECOMMENDED SET = THE NEW PARAMETERS in the new model (abd92b3274). Own / common / 6-day: final 0.96058 / 0.91604 / 0.13286; start 0.99268 / 0.94567 / 0.14001; 26 Dec parameters in the same model 0.98107 / 0.93449 / 0.13983; 26 Dec training in its own model 0.99031 / 1.00662 / 0.16349. Final against start -3.23 / -3.13 / -5.11 %; against the 26 Dec parameters in the same model -2.09 / -1.97 / -4.98 %, better on 31 of 32 dates. The one date that is not better is 2020-12-29, the window that crosses the ORAS5 jump.
  WITHOUT 2020-12-29 (31 dates, dec28/without_seam.py): final 0.95340 / 0.90912 / 0.13171, start 0.98627 / 0.93945 / 0.13915, 26 Dec parameters in the same model 0.97460 / 0.92822 / 0.13893; final against those two -3.33 / -3.23 / -5.35 % and -2.18 / -2.06 / -5.20 %. Same verdict.
  LIMITS: "nothing changes" still scores 0.0917 on the 6-day error, so the model does not beat it. Of the three parts of the energy score the variance part got worse against the start (common scale 0.9431 to 0.9848); mean 0.9088 to 0.8573 and spectrum 0.9851 to 0.9060 improved. Surface temperature got worse on the two snapshot dates (entry of 10:25), not measured on the 32 dates.

## 30 Dec 2026 14:50 surface check on all 32 held-out dates (rule: dec28/snap/surf_prereg.txt): THE PROBLEM HOLDS
Owner chose (30 Dec 13:15): measure the surface on all dates; if it holds, propose ONE weighting with its cost; no training before a new yes.
Day-6 surface temperature RMS error, mean of 32 dates: untrained 0.3318 K, start 0.3544, trained 0.3662; trained against untrained +10.3 % [8.7, 12.1], worse on 32 of 32.
30 new dates alone: +9.8 % [8.2, 11.4], worse on 30 of 30. Against the start +3.3 % (32 of 32), so most of the harm (+6.8 %) came with the older training.
Other fields, trained against untrained, day 6: 97 m temperature -26.9 %, surface salinity -8.3 %, sea level -14.3 %, surface current -13.4 %.
Where: 60-90 N 46 % of the squared-error change, 30-60 N 21 %, 60-90 S 17 %. It is scatter more than mean bias (60-90 N bias stays near zero).
Loss code read: levels count by thickness (top metre about 0.03 % of a deep column); T errors are divided by 4.50 K, u and v by 0.045 and 0.033 m/s.
Next (dec28/weight, training dates only): one-parameter-back forecasts and candidate weightings scored offline; jobs 30345534 30345535 30345536 30345537 30345538 30345539, score 30345543.

## 30 Dec 2026 16:22 weighting test, two rounds on the 4 training dates (dec28/weight/prereg.txt; numbers in logs/ob28_wscore2_30346826.out)
Background mixing K_v alone explains the surface loss (back at 1e-4: -9.1 %, all back -9.0 %), but it helps only the top 6 m and harms 6-100 m (+15 % at 23 m).
Temperature is 0.08 % of the squared distance in the mean term; currents 97 %.
Surface term (3/4 present + 1/4 surface T) prefers K_v 1e-4 (0.9632) to 3.3e-5 (0.9652): it would overshoot. Not proposed.
Hand set (K_h 1000, C_smag 0.15, A_v 1e-3, K_v 3.3e-5; others trained): surface T -4.3 %, top 50 m -0.9 %, 97 m -1.0 %, S -5.3 %, current -2.8 %, sea level -0.8 %, 4 of 4 dates each; present score 0.9748 -> 0.9607.
The training stopped short: 32 updates, learning rate decays to zero while A_v, C_smag rise and K_h falls every epoch. Cost was 28 GPU-hours for 8 epochs.
Held-out check of the hand set: dec28/snap/hand_prereg.txt, jobs 30347612 30347613 30347614 30347615.

2026-12-30 18:41 COLD WATER CHECK (asked by the levante-PRs session, issue 3468)
They saw water of -15 to -40 C within 30 steps from the ORAS5 start in lat-lon runs with GM/Redi whose vertical Redi diagonal is stepped explicitly (config default).
Our training model takes run_omip's production GM/Redi config, which has implicit_K33=True (resolved run_config.json: ocean_config.gm_redi implicit_K33 True, slope_scheme triads, slope_positions mode_b; the same config object feeds the explicit part and the implicit diagonal).
So that cause does not act here by configuration. The saved fields are searched for cold water as an independent check: dec28/cold/cold.py, output logs/ob28_cold_30350511.out.
Lat-lon repairs on main: tracer diffusion merged as PR 3470; polar filter still open. The trainer stays off main until both are in.

2026-12-30 19:19 COLD WATER SEARCH DONE (logs/ob28_cold_30350511.out): no runaway cold water in 68 full-depth window means and 128 forecasts; the coldest daily surface value is -9.7 C (trained), -9.3 (start), -8.5 (hand), -6.6 (untrained), all in the polar top layer, 97 m never below -2.6 C. Cause: no ice formation (known 28 Dec).
HAND SET ON 32 UNSEEN DATES: RULE HOLDS (hand_prereg.txt, logs/ob28_handplot_30350739.out). Day 6 against trained: surface T -5.1 % [-6.1, -4.1] 32/32, 97 m T -0.9 %, surface S -2.5 %, sea level -0.8 %, current -2.5 %. Against untrained: surface T +4.8 % [3.5, 6.0], 97 m T -27.6 %, S -10.5 %, sea level -15.0 %, current -15.5 %.
ICE SPLIT: MIXED (ice_prereg.txt, logs/ob28_ice_30350737.out). Ice (ORAS5 cover > 15 %) is 5.1 % of the area and holds 45 % of the squared surface-T error added by training; open water 55 % (RMS +6.5 % [5.0, 8.0]). Holding the model at freezing in the scoring removes 31 %. Of the hand set's gain 66 % lies in open water, the floor removes 21 %: it does not merely hide the missing ice.
OFFICIAL SCORE OF THE HAND SET submitted: job 30351087, rule dec28/handscore_prereg.txt, output abd92b3274/handset/final. No training started.
GLM: no training now, one longer training after the move to main; mask surface T under observed ice in that loss, narrowly.

2026-12-30 20:24 POLAR FILTER REPAIR = PR 3477 (draft, 44137d4095, owner [levante-PRs]); STAY OFF MAIN UNTIL THEY SAY IT IS MERGED.
Their warning (filtering only the currents after the step is unstable at 1800 s) does not apply to us: our ocean ends at 80 N (north cap), narrowest wet row 79.5 deg, dx 20.3 km, growth only for wave speeds above 8.0 m/s. Arithmetic with their formula, no run.
None of the options the PR refuses is in our resolved settings (forward Euler, triads, eke None, veros_triad_weights False, constant Redi, K_bih 0).
Found by reading and reported to them: the PR's implicit mixing in narrow rows reads self.config, the explicit part the passed config, so coefficients trained through _step_impl(config=...) have no effect or gradient there. Our narrow rows are all land, so our scores would not change. Check that it is fixed before the move.
2026-12-30 20:24 [levante-PRs] confirms the settings mismatch in PR 3477 and says it is repaired there, with tests through _step_impl(config=...) (their word; look at the merged code before the move). They send the merge commit. May follow later and change lat-lon results once more: heat of rain and rivers, #3434, 0.2-0.3 W/m2 (by vote). Before new baselines: ask whether #3434 is in, so they are redone once.

2026-12-30 21:42 OFFICIAL HELD-OUT SCORE OF THE HAND SET: RULE FAILS, NOT PROPOSED (score job 30351087, rule dec28/handscore_prereg.txt, comparison dec28/snap/handscore.py, logs/ob28_handscore_30355321.out; same protocol, 32 dates, paired).
Hand set against trained: energy score 0.94950 against 0.96058, -1.15 % [-1.20, -1.10], lower on 32 of 32; but 6-day error 0.13316 against 0.13286, +0.22 % [+0.21, +0.23], higher on 32 of 32. No blow-up. Condition 2 (6-day error not higher on average) is not met.
Terms: mean -0.04 %, variance -2.44 %, spectrum -0.92 %. By lead day the single-run error is higher on days 1-3 and slightly lower on day 6 (0.1575 against 0.1578).
Hand set against the start of training: score -4.35 %, 6-day error -4.90 %. THE TRAINED SET STAYS THE RECOMMENDED SET.
Codex and GLM on the next step: no training now; one longer training after the repairs on main and refreshed baselines. The owner's answer on holding the training is open.

2026-12-30 21:55 FREEZING POINT DEFAULT (issue 3483, message of [levante-PRs]): main will take the freezing point from the surface salinity instead of a fixed -1.8 C. NO EFFECT ON OUR RUNS, by reading the resolved settings and the trainer, nothing run: sea ice, frazil and freeze floor are off, the surface forcing scheme that has the ice mask is "none", and the trainer steps the model itself, without run_omip's freezing cap. Ice cover is the ORAS5 climatology and only blends the fluxes.
AT THE MOVE TO MAIN: name the freezing scheme in the trainer's run_omip arguments (the default matters as soon as ice or a floor is switched on) and compare the resolved settings before and after. PR 3477: code clean with both reviewers by their word, waits for one confirming run.

2026-12-30 22:34 OWNER'S DECISION: YES, hold the next training until the polar filter repair (PR 3477) is on main. Then one longer training on the repaired model (about 56 GPU-hours for 16 epochs or 112 for 32, plus about 7 for scoring), to be asked again with its exact settings before it starts. This yes starts no training and does not choose the number of epochs.

2026-12-30 22:56 BOTH LAT-LON REPAIRS ARE ON MAIN (PR 3470 e6452d5a05, PR 3477 61d0d022dc; ancestry checked). The condition of the owner's hold is met; the training still needs its own yes.
Read in the merged code, nothing run: the narrow rows take the settings handed to the step, for the explicit and the implicit part; tests cover the values and the gradient. With a trained K_h the largest mixing our setup can give is 3000 + 800 + 800 = 4600 m2/s, below the 28,515 of our last wet row (79.5 deg): only land rows become narrow, our ocean is not touched. None of the refused options is in our setup.
HEAT OF RAIN AND RIVERS (#3434) DOES NOT REACH US: it concerns the option virtual_salt_flux. The saved run_config.json names that option, but it is only the set-up; the trainer replaces it by real_freshwater without normalisation (printed in the training log).
WAIT FOR #3482 BEFORE NEW BASELINES: it changes triads with implicit_K33 slightly above partial bottom cells (their word that this is our set-up; not measured).
SIZE OF THE MOVE: the trainer, its loss and its ERA5 forcing are not on main; the branch has 183 commits since 18 Nov and touches 143 files, many of which main has changed since. Port the needed parts onto a new branch from main, do not merge the old branch.
COST OF NEW BASELINES: 1.84 GPU-hours per score (32 dates), so start + trained 3.7, one-year run 0.7, checks on top: about 6.

2026-12-30 22:57 PR 3482 IS ON MAIN (e014c0558d, contains 3470 and 3477): BASE FOR THE MOVE AND THE NEW BASELINES, once the owner says yes.
CONDITION FOR THE MOVE: the trainer must set implicit_K33=True itself. Until now it comes only from our branch's run_omip.py (_DEFAULT_BATHY_GM_REDI); main's run_omip.py does not set it and the default on main is False until PR 3484 merges. Without it our setup steps the vertical Redi part explicitly, which on the ~1 m top layers at 1800 s overshoots by +102 C in one step (comment in our branch's run_omip.py). Compare ALL resolved settings before and after the move, not only this one.
