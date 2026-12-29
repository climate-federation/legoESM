# ICON wind, thermodynamic and convection diagnostics (nwp_opt_diag_wind_thermo) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage D** (adversarial review, pull request). Hard-form JAX port, bit for bit ICON on the banked columns, the condition is in "The port (stage B)"; smooth differentiable
default with recorded gaps, "The smooth default (stage C)". The section `## HANDOFF` at the end is what the next stage reads first.

Oracle: ICON release-2026.10-public `7de853356c`, `src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90` (sha256 `39e5f10b…7efff99`). The
file holds 49 routines and needs about 40 model modules, so it cannot be compiled alone. The fifteen routines of this unit and
their callees `esat_water` and `vert_integral_vec_1d` are copied WHOLE, byte for byte, with a sha256 per span (`extract.py`,
`banked/extract_manifest.txt`); the third callee, `inversion_height_index`, comes the same way from `mo_util_phys.f90` (sha256
`17437f88…1d39e37`). They are compiled with gfortran 10.2.0 `-O0 -ffp-contract=off` together with ICON's own constants,
index-constant and tuning-configuration modules, the real fortran-support library (`f15d8eb5`) and libiconmath's
`mo_math_constants` (`a66ba16b`). Twelve framework modules are stand-ins that hold storage only (`stubs.f90`): patch, state,
metrics and physics types, one domain, one block, one process, so the halo exchange does nothing. `oracle_wrapper.f90` copies the
inputs into these types and calls ICON's routines (BIND(C)); it contains no arithmetic.

What ICON does with these routines: output diagnostics only. The post-processing scheduler calls them when their field is
requested (`mo_pp_tasks.f90:1296-1423`); the four "maximum since" fields and the updraft duration are updated between output
steps (`mo_nwp_diagnosis.f90:2258-2317`), the sunshine duration at every fast-physics step (`:2476-2492`). They read the model
state and write one field each; nothing feeds back on the model state.

## Scope (coordinator vote Y7)

| ICON routine (line) | what it computes | decision |
|---|---|---|
| `compute_field_omega` (305) | pressure vertical velocity `-rho*g*w`, w averaged from the two half levels | port |
| `compute_field_lpi` (1130) | lightning potential index: column integral between -20 and 0 C, then zero where fewer than half of the neighbouring cells have an updraft | port the column integral, the updraft flag, and the last test with the updraft fraction as a plain input; the average over neighbouring parent cells that makes the fraction is not part of this unit |
| `maximize_field_lpi` (1548) | larger of the LPI and a stored field | not applicable: a bare MAX of two fields over time |
| `compute_field_ceiling` (1610) | height of the lowest cloud base with cover above 1/2; variant 2 accumulates cover upwards with an overlap assumption | port |
| `compute_field_hbas_sc` (1718), `compute_field_htop_sc` (1782) | height of base and top of shallow convection (level numbers from the convection scheme) | port, one helper for both |
| `compute_field_uh_max` (2394) | updraft helicity over a height layer, kept if larger in magnitude than the stored value | port; vorticity is a plain input |
| `compute_field_vorw_ctmax` (2493) | mean vorticity of the lowest layer, kept likewise | port; vorticity is a plain input |
| `compute_field_w_ctmax` (2579) | largest w at the upper edges of the layers centred at most 10 km above sea level | port |
| `compute_field_dursun` (5263) | sunshine duration, its clear-sky maximum, their ratio | port |
| `compute_updraft_duration` (5386) | how long an updraft of at least 10 m/s has lasted, handed on between neighbouring cells | port; the previous duration and mask of the three neighbours are plain inputs |
| `compute_field_wshear` (5555) | wind component at a height above ground minus that of the lowest level | port |
| `compute_field_lapserate` (5617) | temperature gradient between two pressures | port |
| `compute_field_srh` (5737) | storm-relative helicity, storm motion after Bunkers et al. (2000) | port; `vert_integral_vec_1d` exists as `icon_cape_parcel.icon_vertical_integral` |
| `compute_field_visibility` (6044) | visibility near the ground from humidity, hydrometeors, wind shear and sun elevation | port; `esat_water` exists as `icon_cape_parcel.icon_esat_water` |
| `compute_field_inversion_height` (6306) | height of the lowest inversion and of the base of its entrainment zone | port; the search exists as `icon_nwp_util_phys.inversion_height_index` |

The 16 rows are in `docs/icon_port/schemes/nwp_opt_diag_wind_thermo.json`. The other 33 routines of the file belong to
`nwp_cape_parcel` (12), to `nwp_opt_diag_hail_radar`, or are excluded by the scope vote (potential vorticity, supercell index and
moisture convergence need horizontal operators; the soil moisture index is land; `maximize_field_*` are bare maxima).

RULE 4 search (2026-12-24, on `packages` and `src/legoesm`, `*.py`):

| grep | found | used |
|---|---|---|
| `def .*(omega\|lightning\|lpi)` | `_shared.diagnose_grid_w_from_omega`, `omega_to_w`, `subsidence_w_from_omega` (the inverse conversion, w from omega); `_icon_cucalclpi.icon_cucalclpi`, `icon_cucalcmlpi` | no: the last two are ICON's LPI of the convection parameterisation (`mo_cucalclpi.f90`), from the updraft plume and with other weights; this one uses resolved w and prognostic graupel |
| `def .*(ceiling\|sunshine\|dursun\|helicity\|srh\|visib\|updraft\|ctmax)` | no diagnostic of this kind (hits are plume models and mass fluxes) | - |
| `def .*(shear\|lapse_?rate)` | `column_manifest.compute_bulk_shear` (shear between two sigma levels, no interpolation in height), `thermodynamics.moist_adiabat_lapse_rate` | no |
| `def .*(inversion\|esat_water\|vert_integral)` | `icon_nwp_util_phys.inversion_height_index`, `inversion_level_weights`; on main since pull request 3092: `icon_cape_parcel.icon_esat_water`, `icon_vertical_integral` | yes, all three callees |

Repeated for the port (stage B, after the merge of main) with `level_sum\|interp\|sunshine\|dursun\|updraft_dur\|wshear` added: two sequential level sums,
`icon_cape_parcel._level_sum` (private) and `ocean.dynamics.barotropic_common.ascending_level_sum` (a package the atmosphere may not import), vote P12;
no other routine of this kind.

For the smooth default (stage C) `packages/core` and `packages/atmosphere` were searched for `def (smooth|step|max|min|positive|sqrt|floor|cap|presence|power)`: used are `core.smooth`
(`step_rel`, `positive_part_rel`, `positive_part_c1`, `max_c1`, `sqrt_rel`, `stable_div`, `validate_smoothing_width`), `icon_switches` (`Switches`, `and_`, `or_`, `if_`, `is_bool`) and
`icon_nwp_util_phys.inversion_level_weights`. New here because nothing of the kind exists as a public function: the one-sided `MAX`/`MIN` relative to both operands (`max_rel`, `min_rel` are symmetric and
exceed the maximum at a tie, vote C2; `max_c1`, used for the largest w, and `min_c1` have an absolute band) and the search for a level from weights (private in `icon_cape_parcel.py`, from the top; here from the ground, as in vote P12).

## Harness

| file | role |
|---|---|
| `extract.py` | the eighteen spans; both file sha256 pinned; also writes the pair of the control `r8k` |
| `stubs.f90`, `oracle_wrapper.f90` | storage-only framework types; BIND(C) entries |
| `fixtures.py` | fixture inputs (numpy; constants and saturation pressure come from the compiled library) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `selftest`, `uncovered`, `minmax` |
| `port/compare_port.py` | the JAX port against the bank, bitwise; `--mutants` plants one changed operation at a time |
| `port/smooth_gaps.py` | smooth form against hard form per banked column; writes `tests/atmosphere/icon_wind_thermo_diag_smooth_gaps.json` |
| `scripts/cluster/icon_physics/build_run_opt_diag_wind_thermo_oracle.sbatch` | builds and runs everything; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | seven `<case>.npz` (`in_*`, `set_*`, `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Five builds of the same sources. `oracle` writes the fixtures. `cov` (`--coverage`) and `chk` (`-fcheck=all`) rerun the same inputs
and must be bitwise equal. `r8` (`-fdefault-real-8`) must differ in the results of ICON's two default-REAL objects and nowhere else:
the literal in `-log(0.02)` (:6265) and the variable `lapse_lim` (`mo_util_phys.f90:873`). `r8k` has the same flags, but these two objects
are declared REAL(4) in the source: it must be bitwise equal everywhere, which shows that there is no third one the fixtures can feel.
The banked lists (coverage, never-taken branches, `MAX`/`MIN` operands, extraction) must be those of the run, so a branch that is no longer reached fails
the job. Run with

    sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
        scripts/cluster/icon_physics/build_run_opt_diag_wind_thermo_oracle.sbatch

Build output: `/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_wind_thermo/out/optdiag_<job>/`.

## Fixture design

A case is one common model state, and every routine runs on every case. One row per column, level index 0 = model top; `in_z_ifc`
and `in_w` have one more level (last = surface). Level, column and parent numbers (`in_k950`, `in_mbas_con`, `in_mtop_con`,
`in_neighbor_idx`, `in_child_idx`, `in_environ_idx`, `set_kstart_moist`) are ICON's 1-based ones, counted inside the case.

| case | columns x levels | purpose |
|---|---|---|
| `soundings` | 40 x 40, top 30 km | random soundings (seed 41) with ICON's settings: ground at 0 to 3500 m, inversions, storms with graupel and hail, fog, clear air, night, low sun |
| `alt` | 24 x 30, top 24 km | seed 42 and other settings: IFS saturation coefficients, first moist level at 9 km, limited-area branch, time step 22.5 s, other layers, heights and pressures, `tune_dursun_scaling` 0.9 and 1.1 |
| `free_random` | 96 x 12, top 16 km | seed 43, wider ranges (ground to 4500 m, 225 to 315 K) and thick layers |
| `thresholds` | 76 x 16, 750 m layers | a quiet column with one test condition per column, named by its label (the storm columns first get condensate and an updraft at one level, then the change under test): limits exactly and one ulp beside them (next table), irradiances inside and outside of both sunshine ramps (not exactly on their edges) (measured sun by the fluxes, clear-sky sun by the elevation), fog, snow at the melting ramp, wind shear of 4, 5 and 6 m/s, pressures on, above and below the levels searched; two groups of four cells in which a dry cell's updraft decides whether the storm beside it keeps its LPI |
| `low_start` | 40 x 40, top 30 km | seed 44, as `soundings`, but the first level used (`set_kstart_moist`) lies at 2 km and cuts through clouds, storms and inversions; added in stage B (vote P20) |
| `smooth_bands` | 120 x 16, 750 m layers (four columns with 200 m) | added in stage C (vote C13): the quiet column of `thresholds` with two columns for each of the port's smoothing bands, 0.3 and 0.7 of the way into the band (0.15 and 0.4 for the humidity of 98.2 %, where the lower limit of 1 km would hide 0.7). The label names the switch. ICON is on one side of its limit in all of them. Two more groups of four cells for the share of neighbours with an updraft |
| `calm_wind` | 4 x 16 | no wind, uniform wind, shear along v, wind only above 6000 m: without shear in the layers it reads `compute_field_srh` divides 0 by 0 and returns NaN (three columns). The only case where a computed value may be non-finite, and only in `out_srh` (in every case `out_omega_sub` is NaN at the levels ICON was not asked to write) |

Settings and outputs (one output column per settings row where a table is given; ICON's values: `ICON_SETTINGS` in `fixtures.py`):

| outputs | settings |
|---|---|
| `omega`, `omega_sub` | full range; `set_omega_lev` (first level, last level counted from the ground) through ICON's optional arguments, NaN elsewhere = not written |
| `lpi`, `lpi_env` | `set_lpi`: (`inwp_gscp`, `l2moment`) = (2, 0) graupel; (4, 1) graupel + hail; (7, 1) also liquid on graupel and hail. `lpi` = column integral, `lpi_env` = after the test on the neighbourhood |
| `ceiling` | `set_ceiling`: variants 1 and 2 |
| `hbas_sc`, `htop_sc`, `vorw_ctmax`, `w_ctmax` | none; stored values before the call `in_inc_*` |
| `uh_max` | `set_uh_layers`: three (bottom, top) pairs; before the call `in_inc_uh_max` |
| `dursun`, `dursun_m`, `dursun_r` | `set_dursun`: (`tune_dursun_scaling`, threshold, width); `set_dt_phy`, `set_zsct`; before the call `in_inc_dursun*` |
| `wdur`, `wup_mask` | `set_dtime`; before the call `in_inc_wdur`, `in_inc_wup_mask` |
| `wshear_u`, `wshear_v`, `lapserate`, `srh` | `set_wshear_heights`; `set_lapserate` (upper, lower pressure); `set_srh_heights`, `set_srh_layers` (mean-wind depth, lower and upper shear layer, their thickness) |
| `vis` | `set_vis`: six rows (`itune_vis_diag`, `lhave_graupel`, `icpl_rad_reff`, `icalc_reff`); the undoing of the radiation coupling acts in rows 2 to 4 (coupling 1 and `icalc_reff` not 101) |
| `inv_height`, `low_ent_zone` | `set_kstart_moist` (also used by `lpi` and `ceiling`) |

What the fixtures do not try to be (vote S11): a consistent atmosphere in `thresholds`, or a possible time sequence. A change of temperature or pressure there does not recompute
density, Exner pressure and potential temperature (the inversion columns set the Exner pressure to 1 on purpose), and time steps and stored durations are not multiples of each other. ICON does
combine some of them (temperature with Exner pressure in the inversion search, temperature with virtual potential temperature in the visibility, stored durations with the time step), but it takes
each as a separate input and never derives one from another, so the banked output is ICON's answer to exactly the banked inputs. These columns say nothing about realistic values.

**The LPI and its neighbourhood** (vote Q3). `lpi` comes from the whole ICON routine with a table in which every cell is its own parent,
its own four children and its only neighbour. The updraft fraction is then 1 where the column has an updraft of at least 0.5 m/s between
-20 and 0 C, else 0, and where it is 0 the integral is 0 anyway, because both limits are 0.5 m/s in the source (:1202, :1213). So
this output IS the column integral. `lpi_env` comes from the whole routine with a synthetic table (four children per parent, one to four
neighbours, entries with area 0 or exactly 1e-7 that must not count). The job recomputes the fraction from the inputs and requires
`lpi_env` = `lpi` where it is at least 0.5 and 0 elsewhere, bitwise.

**Layouts** (vote Q6). Each case runs as one block with NaN guard columns outside `i_startidx..i_endidx` and again with every column
alone: bitwise equal, or nothing is written. The guard slots keep the caller's pre-fill, except where ICON first sets the whole array to 0
(`lpi`, `wshear`, `lapserate`, `srh`). (That ICON leaves the other `INTENT(OUT)` slots alone is what this compiler does, not a promise of
the standard.) `wdur`, `wup_mask` and `lpi_env` read other columns and run in the block only. The sunshine routine also runs with no and
with one of its two optional fields: the fields that are present do not change, bitwise.

**Ties** (vote Q7). A tie counts only if ICON's own output differs by more than 1e-6 relative between the column on the limit and the one
beside it. The job checks 31 outputs of 15 ties:

| limit | outputs that show it |
|---|---|
| T = tmelt (`<=`, :1263) and T = tmelt - 20 (`>=`, :1264) | `lpi` |
| level-mean w = 0.5 m/s in the integral (`>=`, :1295) | `lpi` |
| level-mean w = 0.5 m/s in the updraft flag (`>=`, :1318), in a cell without condensate | `lpi_env` of the storm beside it |
| cloud cover = 0.5 (`>`, :1685, :1696) | `ceiling`, both variants |
| level at 10000 m (`<=`, :2617) | `w_ctmax` |
| height = top full level (`zint < zu`, :5596) | `wshear_u`, `wshear_v`: 0 at the level, defined just below it |
| pressure = that of the top full level (`pA < pu`, :5685) | `lapserate`, likewise |
| w = 10 m/s (`>=`, :5428) | `wdur`, `wup_mask` |
| net shortwave = 1e-4 W/m2 (`>`, :5351) | `dursun_m` |
| cosine of the zenith angle = 1e-9 (`>`, :5324) | `dursun` |
| new value = - stored value (`>` of the magnitudes, :2474, :2560) | `uh_max`, `vorw_ctmax` (the sign flips) |
| relative humidity of exactly 40 and 98.2 % (`<=`, :6172, :6174) | `vis`, variant 1: the fitted pieces do not join, the visibility jumps from 75841 to 75807 m and from 2123 to 2115 m |
| potential temperature gradient between the REAL(8) and the REAL(4) value of 2 g/cpd | `inv_height` (rule D9) |

Limits where both arms give the same value up to round-off, so that no output shows the arm: the edges of the sunshine ramp (:5331, :5333), pressures and heights
exactly on an inner level (:5685, :5699, :5596; the last bits do depend on the arm, see rule D22), layer bounds exactly on a half level (:2457, :2545, :5968: a layer of thickness 0 adds 0), `visrh` = 10 km
(:6195), all `MAX`/`MIN` limits.

Every full level lies strictly inside its layer (checked by `fixtures.py`). In `thresholds` the job also requires at least three columns inside every
sunshine ramp; it has 3 and 5 (measured sun) and 3 and 5 (clear-sky sun).

Banked size: 943628 bytes for the seven `.npz` files.

## Translation rules

What the Fortran requires. The port follows all of them; their audit record is in "The port (stage B)".

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| D1 | `DO jb`, `DO jc = i_startidx, i_endidx` | columns are independent (block == single columns, bitwise), except the two routines that read neighbours | vectorise over columns; ICON's block and column range is left to the caller |
| D2 | sums over levels: `DO jk = 1, nlev` or `kstart, nlev` | from the model top down; `ceiling` from the ground up (`nlev, kstart_moist, -1`) | sum in that order (`lax.scan`, or `cumsum` where it is bitwise) |
| D3 | `0.5_wp * (w(jk) + w(jk+1))` | half level `jk` is the UPPER edge of full level `jk`; `w_ctmax` (:2618) and `updraft_duration` (:5428) use the half level `w(jk)`, `jk = 1..nlev`, without averaging and without the surface | same indices |
| D4 | `x**2` / `x**3`, `x**4`, `x**5` (:6165, :6175-6176) | `x**2` is `x*x` inline; the higher powers call libgcc's `__powidf2` (the job lists 4 calls): repeated squaring, `x3 = x*(x*x)`, `x4 = (x*x)*(x*x)`, `x5 = x*((x*x)*(x*x))` | write these products, never `pow` |
| D5 | `EXP`, `LOG`, `SIN`, `ASIN`, `x**real` | `-O0` calls glibc `exp`, `log`, `sin`, `asin`, `pow` (`library calls:` in the job log). The visibility has five `pow` calls: `Ccmax**0.88`, `Crmax**0.75`, `Cgmax**0.75` and the two night factors; `Cimax**b_i` and `Csmax**b_s` with the parameter 1.0 are not calls. `SQRT` is inline | the glibc hooks of the existing compare scripts, plus `sin` and `asin` |
| D6 | `MAX`/`MIN`, 57 sites | the operand order is the compiler's and NOT always the source's: `banked/minmax_sites.txt` gives (p, q) with MAX = p > q ? p : q, MIN = p < q ? p : q for each ICON line. Examples: `MAX(q, 0.0)` is (0, q) in the LPI (:1275-1281) but (x, 0) in the visibility (:6253); `MAX(0.0, dursun_r)` (:5373) is (dursun_r, 0). A `?` in the list is the operand the script could not trace: it is the one of the statement that the other column does not name. It matters only for NaN and for the sign of a zero. The list cannot tell the two operands of `rh(nlev)`, `rh(nlev-1)` (:6161, :6168) and of the four old durations (:5464) apart; they are never negative and never NaN in a valid state, so the order has no effect | `icon_switches.fmax_gf10(p, q)`, `fmin_gf10(p, q)` |
| D7 | `-log(0.02)` (:6265) | default-kind literal: REAL(4) argument and REAL(4) logarithm, folded by the compiler to 3.9120230674743652 (REAL(8): 3.912023005428146). The visibility moves by 1.6e-8 relative | `float(np.float32(...))` constant; the `r8` control prints both |
| D8 | `INTEGER :: dt; dt = dtime` (:5400, :5407) | the fraction of the time step is lost: 22.5 s adds 22 s (printed by the job). ICON uses the time step of the base domain for nested domains too | truncate in the hard form (`math.trunc` of a static time step) |
| D9 | `REAL :: lapse_lim` in `inversion_height_index` | rule U1 of `nwp_util_phys`: REAL(4) | reuse the ported function, do not port it again |
| D10 | `MERGE(new, old, ABS(new) > ABS(old))` | equal magnitude keeps the OLD value, also with the other sign | strict `>` |
| D11 | `uh_max` layer (:2441-2446): `zmin = MAX(zsfc, zmin_in)` if `zmin_in < 500`, else `MAX(zsfc + 500, zmin_in)`; `zmax = zmin + zmax_in - zmin_in` | left to right; over high ground the whole layer moves up; the test on `zmin_in` is static | Python `if` on the static bound |
| D12 | layer sums `IF (z(jk+1) <= zmax .AND. z(jk) >= zmin) sum = sum + f*(MIN(..) - MAX(..))` | a layer that only touches the bound adds `f*0`; harmless unless f is not finite (in `calm_wind` it carries the NaN of the storm motion) | keep the condition as written |
| D13 | `lapserate` (:5674-5719): search from the third-lowest level up, with `EXIT` when ALL columns are done | with pressure falling upwards there is one match per pressure, so the `EXIT` has no effect; both pressures limited to the third-lowest level give height difference 0 and the result 0; a pressure above the model top gives 0 | search over all levels; assumption "pressure falls upwards" stated |
| D14 | `srh` start level `k_start` = MINVAL over the block | only saves time: the levels it skips lie above every layer that is averaged (block == single columns, bitwise) | integrate over all levels, or show the skipped terms are exact zeros |
| D15 | `srh` storm motion (:5882-5884): `7.5*v_shear/speed_shear` | no guard: 0/0 = NaN without shear. A wind that is uniform only to round-off gets a storm motion of 7.5 m/s in a direction set by round-off | hard form as is; stage C needs a finite form |
| D16 | visibility: `Ccmax`.. start at 0 and take the maximum over the three lowest levels; `rh` is needed on two of them | negative hydrometeors are cut by the start value 0 | `fmax` chain in ICON's order |
| D17 | visibility (:6257-6262): `beta = a_c*C**b_c + a_i*C**b_i + ... + 1.0e-10_wp` | left to right. ICON's comment lists other coefficients (snow 10.36 C^0.7776, graupel 8.0) than its code (snow 10 to 6 C^1.0, graupel 4.0) | the code's values |
| D18 | `ceiling` variant 2 (:1672-1689) | the overlap factor uses the cover of the level BELOW divided by `MAX(1e-7, cover of this level)`; on the lowest level it is 1; without a base: ground + 16000 m. Variant 1 without a base: height of the top full level | carry the accumulated cover upwards |
| D19 | `dursun_r` (:5368-5374) is updated only where `dursun_m > 0`, but always cut to 0..100 | `dursun_r` without `dursun_m` reads a null pointer in ICON: not run; the port does not offer it (vote Q10) | return the ratio only together with the maximum |
| D20 | `SQRT(q_liqu*q_solid)` in the LPI (:1292) | cloud and rain water are not cut at 0; ice, snow, graupel and (two-moment) the sum graupel + hail are (:1275-1281). A negative sum of cloud and rain water gives NaN where `q_solid` is positive (with `q_solid` = 0 the argument is a signed zero). For `inwp_gscp` 7 the liquid on graupel and hail is added AFTER the cut (:1285). Not banked (vote Q13): all fixtures have non-negative cloud water, rain and liquid on graupel and hail | documented input range |
| D22 | level searches of `wshear` (:5596) and `lapserate` (:5685, :5699) | half-open intervals: `z(jk) <= z < z(jk-1)`, `p(jk-1) < p <= p(jk)`. For a value exactly on an inner level both take the layer ABOVE that level, and the last bits depend on it; at the top full level there is no match and the result is 0 | the same open and closed ends |
| D23 | sign of `lapserate` (:5718) | `(T(pu) - T(pl)) / (z(pu) - z(pl))`, negative when the air cools with height; ICON's header comment gives only the temperature difference | same sign |
| D21 | constants | printed by the job: grav 9.80665, rd 287.04, cpd 1004.64, rdv, o_m_rdv, tmelt 273.15 | `constants.*_icon` |

Switches on model state (for stage C; every one needs a smooth form or a recorded reason):
- `lpi`: two temperature limits, updraft limit 0.5 m/s, graupel ramp 2e-4 to 1e-3, cuts at 0, square roots at 0, division by the depth, flag, fraction < 0.5;
- `ceiling`: cover > 0.5, first level found, `MAX`, `MIN(EXP, ratio)`;
- `uh_max`, `vorw_ctmax`: `MAX(w, 0)`, larger magnitude replaces; `w_ctmax`: `MAX` (heights are static);
- `dursun`: sun above the horizon, ramp (already smooth inside), net flux > 1e-4, elevation > 1e-4, ratio limits;
- `updraft_duration`: w >= 10 m/s, masks, `MAX` over neighbours (an integer mask cannot carry a gradient);
- `wshear`, `srh`: heights only, so static, except the division by the shear speed;
- `lapserate`: pressure searches and limits, height difference >= 1e-6 m;
- `visibility`: saturation cap, `MAX` of the undoing, two-level and three-level maxima, humidity fit pieces, lower cut 1 km, shear ramp and `visrh < 10`, snow melting ramp, 90 km cap, night factor limits, sun ramp, minimum of both visibilities, powers 0.88 and 0.75 at 0;
- `inversion_height`: `inversion_level_weights` exists; `hbas_sc`, `htop_sc`: level numbers and convection type are inputs.

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/icon_wind_thermo_diagnostics.py`: ICON's exact arithmetic and evaluation order with all widths at 0 (`ICON_WIND_THERMO_DIAG_HARD_LIMIT`).
It equals the compiled ICON bit for bit in all 22 outputs of the 400 banked columns, eager and under jit, on this condition: x64, glibc's `exp`, `log`, `sin`, `asin` and `pow` in
place of XLA's, and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`. "Bit for bit" here: every number has the same bits, the sign of zero included, and
NaN stands at the same places (`srh` without shear, `omega_sub` outside its levels); the bits of a NaN are not compared. The module as shipped is measured under "Round-off".

| ICON routine | port |
|---|---|
| `compute_field_omega` | `icon_omega` |
| `compute_field_lpi` | `icon_lpi_column` -> index of the column, updraft flag; `icon_lpi_environment` -> the last test, with the updraft fraction as an input |
| `compute_field_ceiling` | `icon_ceiling` |
| `compute_field_hbas_sc`, `compute_field_htop_sc` | `icon_shallow_convection_height`, called with the level of the base or of the top |
| `compute_field_uh_max`, `compute_field_vorw_ctmax`, `compute_field_w_ctmax` | `icon_updraft_helicity_max`, `icon_vorticity_ctmax`, `icon_w_ctmax` |
| `compute_field_dursun` | `icon_sunshine_duration` -> `dursun, dursun_m, dursun_r` |
| `compute_updraft_duration` | `icon_updraft_duration` -> duration, mask |
| `compute_field_wshear`, `compute_field_lapserate`, `compute_field_srh` | `icon_wind_shear`, `icon_lapse_rate`, `icon_storm_relative_helicity` |
| `compute_field_visibility` | `icon_visibility` |
| `compute_field_inversion_height` | `icon_inversion_height` -> height of the inversion, height of the base of its entrainment zone |

Conventions: arrays `(..., nlev)`, half levels `(..., nlev + 1)`, index 0 = model top; level numbers are ICON's minus one; `kstart` is a static integer and checked.
`IconWindThermoDiagConfig` holds ICON's four namelist settings and the five widths of stage C; layer heights, pressures, thresholds and time steps are arguments without defaults. Which hydrometeors exist is
given by the arrays passed, not by scheme numbers. ICON's PARAMETERs and literals are module constants. Reused: `icon_cape_parcel.icon_vertical_integral` (the three layer integrals),
`icon_esat_water`; `icon_nwp_util_phys.inversion_level_weights` (one-hot at width 0; stage B used `inversion_height_index`, which calls it); `icon_switches.fmax_gf10`, `fmin_gf10`; `constants.*_icon`. No constant was added. Stage B changed no existing file outside this unit; stage C changed two, see "The smooth default".

What stays outside, as in the scope: ICON's block and column ranges, the average over neighbouring parent cells between the two LPI functions (written once more in
`port/compare_port.py`, fed with the port's own flag), the choice of neighbours of the updraft duration.

### Audit record of the rules

"Mutant" = a site of `compare_port.py --mutants`: 54 planted one-operation changes; `tests/atmosphere/test_icon_wind_thermo_diag_oracle.py` requires for each exactly the
outputs that must notice it. "Read" = checked against the Fortran text only: no fixture can tell the alternative apart. Every rule also rests on the bitwise comparison of all cases.

| rule | assumption | evidence beyond the comparison | known failure condition |
|---|---|---|---|
| D1 vectorise over columns | columns independent | stage A: block == single columns; `test_any_batch_shape` | - |
| D2 order of sums | - | `lpi_sum_order`, `lpi_order`; the layer integrals by the reused function (its own bank) | other XLA flags, see "Round-off" |
| D3 half levels | - | `w_ctmax_level`, closed-form tests of omega and of the cell tracks | - |
| D4 powers as products | gfortran 10.2 `-O0` | `vis_power_order` | an ICON built with `-ffast-math` |
| D5 glibc functions | glibc 2.28 | `--no-libm`, see "Round-off" | another libm: last bits |
| D6 operand order of `MAX`/`MIN` | object code of gfortran 10.2 `-O0` | read. Two deviations, both without effect on valid input: `icon_vertical_integral` has `MAX(z, bound)` where :2465 and :2550 have `MAX(bound, z)` (vote P11); the four old durations go through `jnp.maximum` (vote P13) | NaN inputs; +0 against -0 |
| D7 single-precision `-log(0.02)` | default real is REAL(4) | `vis_double_log`; closed-form fog visibility to 1e-12 | an ICON built with `-fdefault-real-8` |
| D8 whole seconds | - | `updraft_whole_seconds`, `test_updraft_duration` | - |
| D9 REAL(4) lapse limit | - | the two designed columns of `thresholds` | as D7 |
| D10 equal magnitude keeps the old value | - | `magnitude_tie` | - |
| D11 lifted helicity layer | the lower bound is static | `uh_lift`, `uh_top`, closed form over ground at 1800 m | - |
| D12 layers that only touch a bound | - | read: for a finite value they add 0, so no fixture can tell | - |
| D13 lapse rate search | pressure falls upwards | `lapse_limit`; two closed-form zeros | pressure that rises upwards: the port takes the lowest bracketing layer, ICON the highest or what its block-wide `EXIT` leaves (vote P10) |
| D14 no start level for `srh` | - | the comparison: the skipped layers lie above every bound | - |
| D15 storm motion | - | `srh_right_mover`, `srh_sign`, `srh_shear_order`; straight westerly shear in closed form; three NaN columns | no shear: NaN, as in ICON |
| D16 maximum over three levels | - | `vis_levels` | - |
| D17 the code's coefficients | - | `vis_snow`, `vis_undo_graupel`, `vis_coefficients`; closed-form fog | - |
| D18 ceiling | - | `ceiling_tie`, `ceiling_accumulated`, `ceiling_overlap`, `ceiling_highest`, `ceiling_first_level` | - |
| D19 relative sunshine | - | `sun_ratio_kept` | - |
| D20 negative liquid water | cloud and rain water are not negative | read | negative `qc + qr` where `q_solid` is positive: NaN, as in ICON |
| D21 constants | - | every comparison | - |
| D22 half-open searches | - | `shear_lower_tie`, `lapse_tie` | - |
| D23 sign of the lapse rate | - | closed form: -6.5e-3 K/m | - |
| D24 (new) the ceiling's scan starts from the lowest layer, `MAX(clc, 0)`, instead of an iteration with overlap factor 1 (vote P18) | `1*MAX(c, 0) + 0*(...)` is `MAX(c, 0)` for a finite cover | the comparison | an infinite cover |
| D25 (new) `kstart` | - | `lpi_first_level`, `ceiling_first_level`, `inversion_first_level` on `low_start`; no older case could see it | - |

Trap found on the way (D24): with ICON's loop written literally as one scan over all levels, XLA's CPU compiler (jax 0.9.1) ends with a segmentation fault on variant 2 of the ceiling under
`--xla_disable_hlo_passes=algsimp` (jobs 11942991, 11942993; alone in job 11943024). Under default flags the same code compiled (job 11942992). The same crash is known from another ICON port (`nwp_stoch_pattern_generator`: a gather followed by arithmetic with this pass off); the cause inside XLA was not looked for.

### Round-off

The hard form with XLA's functions and default flags (x64, CPU; job 11945618, seven cases): 267 of 308 arrays are bitwise, the other 41 differ in their last digits. No banked output
jumps, so no comparison with a visible effect falls on the other side. Largest differences: visibility 1.4e-9 m, clear-sky sunshine 6.1e-11 s, helicity 2.3e-13 m2/s2, wind shear 3.6e-15 m/s, lapse rate 2.8e-17 K/m, relative sunshine 1.4e-14 %.
Eager, only the sunshine and the visibility differ: their functions are XLA's.

## The smooth default (stage C)

Five widths in `IconWindThermoDiagConfig`; 0 is ICON's hard switch for each of them alone. Every ramp is C1 and one-sided: on ICON's threshold and on one side of it the value is ICON's, on the
other side the ramp ends after the band, and from there on the value is ICON's again.

| width (default) | form |
|---|---|
| `temperature_width_K` (0.1 K) | step `t*t*(3 - 2t)` over this many K (`step_rel`) |
| `comparison_rel_width` (0.01) | the same step over 0.01 (abs(a) + abs(b)), or over 1 % of a layer's thickness or of the time step |
| `limiter_rel_width` (0.01) | `MAX(limit, x)`: exactly `limit` while x does not exceed it, `limit + d t (2 - t)` with d = x - limit and t = d / band over the band, then exactly x; `MIN` is its mirror image. Band: 0.01 times a constant limit, the depth of a ramp, the size of the quantity (cover 1, relative humidity 100 %, the time step for a duration) or, for the three concentrations, the inversion and the two visibilities, abs(a) + abs(b) of the two |
| `presence_width` (1e-9) | the step from 0 on, times x or x**b; the band is 1e-9 kg/m3 of a hydrometeor (1e-6 g/m3, the unit of ICON's formula) and 1e-9 of the mass of the air column for the column water |
| `wind_width_m_s` (0.01 m/s) | C1 positive part of w, C1 maximum of w over the levels, step in the speed of the wind shear |

Just beyond a threshold the gap is the whole jump that ICON makes there; `thresholds` holds such columns one ulp beyond: LPI 6.1 J/kg, ceiling 10.4 km, `uh_max` 550 m2/s2, `vorw_ctmax` 0.02 1/s, updraft duration 122 s, clear-sky
sunshine 20 s per step, relative sunshine 70 points, lapse rate 6.5e-3 K/m, visibility 34 m.

Gaps in the table: smooth default (all widths) minus ICON in the column at 0.3 / 0.7 of the band (`smooth_bands`; table `icon_wind_thermo_diag_smooth_gaps.json`, job 11945868); "random" = largest gap of the four random cases with
this width field alone.

| site (ICON line) | ICON | smooth default | width | gap at 0.3 / 0.7 |
|---|---|---|---|---|
| LPI, 0 C and -20 C (:1263, :1264) | level counts or not | weight of the level in the sum and in the depth | temperature | 5.0 / 1.6 J/kg |
| LPI, only such a level | mean over the layer | the mean times the weight that there is a layer | temperature | 19 / 5.3 J/kg |
| LPI, w >= 0.5 m/s (:1295, :1318) | IF | weight | comparison | 0.047 / 0.013 J/kg |
| LPI, updraft flag | 0 or 1 | 1 minus the product of (1 - weight) | temperature, comparison | with the next row |
| LPI, share of neighbours < 0.5 (:1526) | 0 or the index | weight times the index | comparison | 4.8 / 1.4 J/kg |
| LPI, graupel ramp 2e-4, 1e-3 (:1300) | corners | rounded over 1 % of the ramp | limiter | 0.0067, 0.0092 / 0.0029, 0.0039 J/kg |
| LPI, three factors sqrt(ab)/(a+b) (:1288-1292) | infinite slope at 0 | C1 bridge where the factor is below 0.01 | limiter | ice, snow 0.0030 / 0.0010, liquid 0.045 / 0.016 J/kg; random 0.66 |
| LPI, `MAX(graupel + hail, 0)` before the liquid on them (:1277, :1285) | corner | C1 | limiter | 1.1e-4 / 4.4e-5 J/kg |
| ceiling, cover > 1/2 (:1685, :1696) | lowest level found, else a fixed height | mean over the levels, each with the weight that it is the lowest; the rest on ICON's height for "none" | comparison | 2.3 km / 650 m, variant 2: 3.2 km / 240 m; random 1.2 km |
| ceiling, `MIN(EXP, ratio)`, `MAX(cover, cover below)` (:1675-1679) | corner | C1 | limiter | through the cover, in the middle of its band: visible in the height, see the test |
| `uh_max`, `vorw_ctmax`: larger magnitude (:2474, :2560) | MERGE | mean of new and old | comparison | 430 / 120 m2/s2, 0.016 / 0.0043 1/s |
| `uh_max`, `MAX(w, 0)` | corner | C1 over 1 cm/s | wind | 0.081 / 0.035 m2/s2; random 0.0037 |
| `w_ctmax`, `MAX` over the levels (:2618) | corner | C1 over 1 cm/s, never above the largest w | wind | 0.0015 / 0.0006 m/s; random 0 |
| updraft duration, w >= 10 m/s (:5428) | mask | weight 0..1, handed on; duration = weight times (longest + step) | comparison | 94 / 26 s, mask 0.78 / 0.22 |
| updraft duration, longest of four (:5460) | corner | C1 | limiter (of the time step) | 0.017 / 0.0099 s |
| sunshine, net flux > 1e-4 W/m2 (:5351) | step added or not | weight times the time added | comparison | 16 / 4.3 s of 20 s |
| sunshine, sine ramp of the irradiance (:5331, :5333) | C1 already | unchanged | - | - |
| sunshine, ratio once `dursun_m` > 0 (:5370) | old or new ratio | step over 1 % of the time step, between ratios already cut to 0..100 | comparison | 55 / 15 points; random 39 |
| sunshine, ratio cut to 0..100 (:5373) | corners | C1, exact at 0 and 100; the old ratio, a result of this function, is cut exactly (vote V7: a smooth cut shrank a stored 0.5 % to 0.375, 0.229, ... call after call) | limiter | 0.15 / 0.063 points |
| sunshine, (water / sine)**0.4 at 0 (:5354) | infinite slope | fades below 1e-9 of the air mass | presence | 0.097 / 0.038 s |
| lapse rate, layer that holds the pressure (:5685, :5699) | corner of the interpolation | mean over 1 % of the layer, at most over the thickness of the layer above (only for layers more than 100 times thinner than the next) | comparison | 3.6e-6 / 2.3e-6 K/m |
| lapse rate, pressure above the model top | 0 | fades to 0 over the first 1 % of the top layer | comparison | in `thresholds`: 6.5e-3 K/m one ulp from the top level |
| lapse rate, limit at the third-lowest level (:5662, :5663) | corner | C1 | limiter | 6.3e-6 / 2.8e-6 K/m; random 1.4e-5 |
| lapse rate, two heights apart by 1e-6 m (:5717) | 0 or the gradient | step over 1 % of the thickness of the layer above the third-lowest level | comparison | 5.3e-3 / 1.8e-3 K/m |
| helicity, storm motion (:5882-5884) | 0/0 = NaN without shear | the 7.5 m/s times a step in the shear | wind | 29 / 8.1 m2/s2; finite in the three NaN columns of `calm_wind` |
| visibility, humidity fit at 40 and 98.2 % (:6172, :6174) | jump | mean of the two pieces | comparison | 56 / 44 m; 300 / 570 m at 0.15 / 0.4 |
| visibility, saturation, larger of two humidities (:6140, :6161, :6168) | corners | C1 | limiter (saturation, 100 %) | 320 / 260 m; 170 / 76 m; random 310 m |
| visibility, inversion of 5 K (:6163), lower limit 1 km (:6185) | corners | C1 | limiter | 69 / 30 m; 1.5 / 0.63 m |
| visibility, wind ramp 4 and 6 m/s, haze below 10 km (:6194, :6195) | corners | C1 | limiter | 13 / 5.7 m; 7.4 / 3.2 m |
| visibility, speed of the wind difference at 0 | infinite slope | slope 0 there, value unchanged | any | 0 |
| visibility, precipitation taken out of the totals (three limits, :6142-6145) | corners | C1 | limiter | 0.25 / 0.14 m of about 60 m |
| visibility, largest of three concentrations (:6243-6248) | corners | C1 | limiter | 0.34 / 0.15 m |
| visibility, concentration at 0, to the power 0.88, 0.75, 1 | infinite or one-sided slope | fades below 1e-9 kg/m3 | presence | cloud water 5.4 / 3.1 m, ice 1.5 / 0.95, graupel 1.1 / 0.55, rain 0.59 / 0.31, snow 0.027 / 0.017 |
| visibility, snow melting 271.15 to 272.15 K (:6253) | corners | C1 | limiter | 0.98 / 0.42 m; 2.7 / 1.2 m |
| visibility, cap of 90 km (:6265), night factor 1.25 and 2.25 (:6275) | corners | C1 | limiter | 250 / 320 m; 0.23 / 0.10 m; 4.2 / 1.8 m |
| visibility, smaller of haze and hydrometeors (:6281) | corner | C1 | limiter | 31 / 13 m |
| inversion height, three comparisons of temperature gradients | lowest inversion | mean over the inversions found, weights of `inversion_level_weights` | comparison | 630 / 170 m, both heights |
| denominator floors 1e-20 kg/kg (LPI) and 1e-7 (ceiling), guards against 0/0 | corner | C1 over the last 1 % BELOW the floor, so the denominator is never below the sum (the cover) and the charge stays at most 1 | limiter | only seen with condensate of 1e-20 kg/kg or covers of 1e-7, which no banked column has: closed form, bound and derivative in `test_floors_of_the_denominators` (vote V5, replaces C16) |

What it breaks or changes besides:
- The result of `icon_lpi_column` for the updraft and the mask of the updraft duration are weights, not booleans (hard form: booleans).
- A negative sum of cloud and rain water, NaN in ICON where there is solid water, adds nothing to the default LPI.
- Bounds hold: no `MAX`/`MIN` passes the larger or smaller operand, the ratio stays in 0..100, the accumulated cover in 0..1, the largest w kept over time never exceeds the largest value offered and never falls.
- A maximum by magnitude (`uh_max`, `vorw_ctmax`) CAN fall: while a new value of the other sign is less than 2 % larger in magnitude, the stored value is a mean of both and may be close to 0. A later value that is weaker than ICON's
  maximum then takes its place. After 0.01 and -0.0101 1/s the default holds 2.5e-5, then 0.005 where ICON keeps -0.0101 (`test_a_maximum_of_the_other_sign_can_lower_the_stored_magnitude`, vote V1). Any continuous form has to pass through 0
  between the two signs.
- With two inversions in question the two heights are means; the base is the mean over the SAME searches as the height and therefore not above it. This needs the joint weights "base here and inversion
  found"; the marginal weights that existed also hold the searches that end without an inversion, whose base has moved up to 3000 m.

Not smooth, and exact:
- Whether there is an inversion: -99.99 is a flag (vote C4). Both heights jump where the last candidate disappears.
- Tests on heights (`w_ctmax` below 10 km, helicity and shear layers, wind shear heights, `k950`, the limits of 100 m and 3000 m of the inversion search), on the sun's position (`cosmu0` > 1e-9, sine > 1e-4, twilight), `ktype` and level numbers: not model state.
- The cut of the stored relative sunshine to 0..100 (vote V7), the limit of the band of the lapse rate by the layer above (no model grid reaches it), and `depth > 1e-30 m` in the LPI, a guard against 0/0: the depth is there times a weight that vanishes with it.
- `MAX(ice, 0)`, `MAX(snow, 0)` in the LPI: at 0 the root that follows has slope 0, the product is C1. `MAX(graupel, 0)` without liquid on it: the ramp is 0 up to 2e-4.
- A cover, a duration and the grid-scale condensate are not negative; at 0 the derivative is the one towards positive values.
- A maximum by magnitude (`uh_max`, `vorw_ctmax`) has no derivative at the one point where the new and the stored value are both 0. The one returned follows the new value (vote C20).
- `asin` at a sun in the zenith (infinite slope): its sine is set to the cosine of the zenith angle there, the same value (hard form too, still bitwise).

Existing files changed by stage C: `icon_nwp_util_phys.inversion_level_weights` got two optional arguments, `inversion_only` (vote C5) and `exact_heights` (vote C27); without them every
result is as before, bit for bit (job 11948534), and its own tests pass unchanged. The pull request names both (coordinator, 2026-12-25). `param_collector.SPEC_MODULES` got one line.

### Search for jumps and corners that nobody named

Every routine at the default along random straight lines through model state (all columns of `soundings`, `free_random`, `alt` and `low_start` at once, 2001 points per line, value and forward derivative). Physical ranges are kept: signed fields
vary linearly, non-negative ones as a square, the cover and the stored relative sunshine as a sine squared; heights and the sun do not vary. The steepest places are cut eight times into sixteen parts: what keeps its size down to a width of
2e-13 is a jump or a corner. The hard form shows them in 22 of 44 searches (22 outputs, value and derivative) on `free_random` (job 11949137). The default (jobs 11949372 to 11949375, on e0de7838c4) shows the one that is documented, both
heights of the inversion where the last candidate disappears, and otherwise only round-off: the updraft mask is 1 but for 2e-16, the wind shear at 5 m above ground is 0 but for 2e-15 m/s. Script `scanD.py` in the log directory.

In float32 the values and directional derivatives of all routines on all 400 columns were compared with those of float64 at the same inputs (`scanF.py`, job 11949371): no value or derivative is finite in one precision only, and 21 of 32616 derivatives differ by more than 1 %, in columns inside a band or within a rounding error of a threshold.

### Tests of the smooth form

`tests/atmosphere/test_icon_wind_thermo_diag_smooth.py`: the recorded gap of every column (each width alone, and all; `icon_gaps`); every band column moves when the width of its switch is set to 0; `check_grads` and
a finite, non-zero derivative through every switch, different from the one without the switch; a finite gradient of every output on all 400 columns, in float32 on two cases, and jit equal to eager; the limit of bands a million times
narrower (random columns: the hard form to 1e-9); closed forms of the blends; C1 at 0 of the largest w, slope at a cover of 0; exact height limits; the base never above the inversion. The closed-form tests of `test_icon_wind_thermo_diag_oracle.py` run on the default and on the hard form; `test_hard_form_close_to_a_threshold` holds two inputs just beyond a threshold: closed form for the hard form, between the two sides for the default.

## Evidence (stage A)

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_wind_thermo/oracle_<job>.log`.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11942477 | afcb01bc22 | first build and run; the `r8` gate and the self-test failed | `visibility by at most 1.98e-08 relative -> FAILED`: the bound of 1e-8 had been a guess. The night factor `(vis/0.05)**0.25` of variants 2 and 3 multiplies the 1.59e-8 of the literal by 1.25; the bound is now that product. The self-test had a bug for arrays with two axes |
| 11942501 | e9b5b13ce6 | fixtures with more clear air near the ground and two more columns (500 hPa above the model top; gradient decreasing upwards); wrote the five banked files | `RESULT fixtures 5 cases written`; `RESULT selftest: 9 planted differences rejected, clean pairs accepted`; its only failed gate is the missing bank |
| 11942550 | 22f3718729 | verification of the banked files | `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE (420 arrays)`; `INFO regenerated fixtures equal the banked ones: BITWISE`; `ORACLE_JOB_DONE` |
| 11942586 | 7db0420046 | the same, with the final list of `MAX`/`MIN` operands; the harness that codex and GLM reviewed | `# 57 sites`, `ORACLE_JOB_DONE` |
| 11942679 | 75fad6c75b | after review round 1: twelve more columns in `thresholds`, stricter gates; wrote the banked files as they are now | `RESULT ties: all 15 designed ties visible in ICON's output`; `RESULT selftest: 10 planted differences rejected, clean pairs accepted`; its only failed gate is the comparison with the older bank |
| 11942728 | 857ba79993 | verification of the banked files | `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE (420 arrays)`; `INFO regenerated fixtures equal the banked ones: BITWISE`; `ORACLE_JOB_DONE` |
| 11942784 | dd8ad145ce | the same after review round 2 (the harness as it is now; later commits change this file only) | the lines below, `ORACLE_JOB_DONE` |

`banked/manifest.txt` is that of job 11942679, which wrote the fixtures. Decisive lines of job 11942784:
- `RESULT compare .../fix_oracle vs .../fix_r8k: BITWISE (420 arrays)`, the same for `fix_cov` and `fix_chk`;
- `RESULT r8 control: differs in ['alt/out_vis', 'free_random/out_vis', 'soundings/out_vis', 'thresholds/out_inv_height', 'thresholds/out_low_ent_zone',
  'thresholds/out_vis'], visibility by at most 1.98e-08 relative -> AS DESIGNED, BITWISE elsewhere (420 arrays)`;
- `RESULT -log(0.02) as REAL(4) = 3.9120230674743652: visibility 101.13570625009223 m, closed form 101.13570625009223 m`, and for the `r8` build
  `as REAL(8) = 3.912023005428146: visibility 101.1357046460403 m, closed form 101.1357046460403 m`;
- `RESULT ties: all 15 designed ties visible in ICON's output`; `RESULT sunshine ramp: columns inside it, per setting: {'dursun': [3, 5], 'dursun_m': [3, 5]}`;
  `RESULT updraft duration: a time step of 22.5 s adds 22.0 s`;
- each case: `block with guards == single columns: BITWISE`; LPI > 0 with an updraft fraction below / exactly / above 0.5: 8 / 5 / 1 columns in `soundings`,
  5 / 2 / 0 in `alt`, 14 / 5 / 4 in `free_random`, 7 / 1 / 0 in `thresholds`;
- coverage: `Lines executed:98.45% of 582`, `Taken at least once:84.49% of 432` for the seventeen spans of `mo_opt_nwp_diagnostics.f90`; `RESULT uncovered: 9 lines and 72
  branch outcomes in 18 routines`.

## Evidence (stage B)

Main was merged into the branch a first time at `2ce4aa0bdd` (the coordinator's permission of 2026-12-24 19:42, no conflict), for `icon_cape_parcel.py`. The oracle job ran again on the merged head: job
11942994, `ORACLE_JOB_DONE`.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11942991, 11942993 | faa3f2b0b5 | first comparison and mutants | eager bitwise, then `Segmentation fault` while compiling the ceiling (D24) |
| 11943028 | e136623ed0 | five cases | `RESULT port-vs-oracle (hard, libm=True): 5 cases, 220 arrays, 220 BITWISE, 0 differ` |
| 11943030 | e136623ed0 | mutants | `ceiling_first_level on alt: SURVIVED`: no case could see the first level used, hence `low_start` |
| 11943058 | 756b87a8ef | oracle with the case `low_start`; wrote `banked/low_start.npz` | the other five files have the same sha256 as before; coverage, never-taken branches and operand lists unchanged; its only failed gate is the count of banked files |
| 11943071 | c45a86b0e6 | verification of the bank | `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE (504 arrays)`; `ORACLE_JOB_DONE` |
| 11943067 | c45a86b0e6 | six cases | `RESULT port-vs-oracle (hard, libm=True): 6 cases, 264 arrays, 264 BITWISE, 0 differ` |
| 11943068 | c45a86b0e6 | XLA's functions, default flags | `RESULT port-vs-oracle (hard, libm=False): 6 cases, 264 arrays, 230 BITWISE, 34 differ` |
| 11943177 | 97ffc461b0 | ten rule-check files | `3 failed, 19093 passed, 3230 skipped`: the contract and the parameter spec of stage C are missing, and `test_no_canonical_formula_reimpl[exner_potential_temperature]`, whose two files (`inertio_gravity_3_2.py`, `gravity_wave_3_1.py`) this branch does not touch |
| 11943376 | 574e6cd6fb | the module after both review rounds, six cases | `RESULT port-vs-oracle (hard, libm=True): 6 cases, 264 arrays, 264 BITWISE, 0 differ` |
| 11943377 | 574e6cd6fb | XLA's functions, default flags | `RESULT port-vs-oracle (hard, libm=False): 6 cases, 264 arrays, 230 BITWISE, 34 differ` |
| 11943378 | 574e6cd6fb | mutants | `RESULT mutants: 54 of 54 noticed; survived []` |
| 11943379 | 574e6cd6fb | the test file | `71 passed in 240.40s` |
| 11943380 | 574e6cd6fb | the test file with numpy's AVX-512 loops off (`nocpu.sbatch`) | `INDICATOR ... = 0.350248`, `71 passed in 262.46s` |
| 11943757 | c1f5008537 | collection of all tests of `tests/atmosphere` in one process; constants, coefficients and private-import checks | `12681/12735 tests collected (54 deselected)`, no error; `7847 passed, 2 skipped` |
## Evidence (stage C)

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11944414 | 1e59b9a12a | oracle with the case `smooth_bands` | the other six files have the same sha256 as before; one more branch outcome taken (`vert_integral_vec_1d` :5983: a mean over a layer above the model top); its failed gates are the count of the banked files and the two lists with this branch |
| 11944430 | 68ff3cd495 | gaps with the roots of the LPI bridged where ab/(a+b)**2 < 0.01 | the LPI changes in 7 of 7, 18 of 23 and 13 of 14 columns with an LPI (`alt`, `free_random`, `soundings`), by up to 22 J/kg, once 9.08 of 9.14 J/kg: hence the narrower band (vote C18) |
| 11944488, 11945325 | 55313eb624, 5d99a7887e | oracle again after changes of `smooth_bands` | `ORACLE_JOB_DONE` |
| 11945585 | 47288099b0 | oracle, the bank as it is now | `ORACLE_JOB_DONE`; the other six files, `coverage.txt` and `uncovered.txt` equal to the banked ones byte by byte |
| 11945616 | 7f2c0cfe8e | gaps after review round 2 | `EXIT=0`; 679 recorded gaps |
| 11945868 | 6c4f90e555 | gaps after review round 3, the recorded table | the same 679 entries, largest change 2.8e-14 |
| 11945869 | 6c4f90e555 | port against the bank | `RESULT port-vs-oracle (hard, libm=True): 7 cases, 308 arrays, 308 BITWISE, 0 differ` |
| 11945618 | 7f2c0cfe8e | the same with XLA's functions and default flags | `7 cases, 308 arrays, 267 BITWISE, 41 differ`, sizes under "Round-off" |
| 11945619 | 7f2c0cfe8e | planted changes (`EXIT=4` is the script's code for "all noticed", 5 for a survivor) | `RESULT mutants: 54 of 54 noticed; survived []` |
| 11945651 | 3f26a7e34f | both test files with numpy's AVX-512 loops off | `INDICATOR ... 0.350248`; 182 passed, 1 failed: the new test at 0 compared a slope of -1.3e6 to an absolute 1e-3, corrected to a tolerance relative to the slope |
| 11945650 | 3f26a7e34f | `--collect-only tests/atmosphere` | `12793/12847 tests collected (54 deselected)`, no error |
| 11946003 | 6cde5be6ca | the five tests added after the reviews, on the present module and on the one they were written against | each passes on the present one and fails on the old one (582073cc29, 3f26a7e34f, eabd6f3414) |
| 11946015, 11946016 | 98a32fb04c | both test files | `101 passed`, `83 passed` |
| 11946017 | 98a32fb04c | tests of `icon_nwp_util_phys` and `param_collector` | `248 passed` |
| 11946018 | 98a32fb04c | ten rule-check files | `1 failed, 15697 passed, 4 skipped`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, see "Second merge of main" |
| 11946019 | 98a32fb04c | `--collect-only tests/atmosphere` | `12794/12848 tests collected (54 deselected)`, no error |
| 11946020, 11946021 | 98a32fb04c | port against the bank; planted changes | `308 arrays, 308 BITWISE, 0 differ`; `54 of 54 noticed; survived []` |
| 11946022 | 98a32fb04c | both test files with numpy's AVX-512 loops off | `INDICATOR ... 0.350248`, `184 passed` |
| 11946023 | 98a32fb04c | oracle, against the bank | `BITWISE (588 arrays)`, `ORACLE_JOB_DONE` |
| 11946236 | c297279173 (origin/main) | `test_no_formula_reimpl.py` | `29 passed` |
| 11946235 | tree of `git merge-tree` of 98a32fb04c and c297279173, no conflict, not a commit | ten rule-check files, `test_param_collector.py`, `test_icon_wind_thermo_diag_oracle.py` | `15841 passed, 4 skipped`, no failure |
| 11946531, 11946532, 11946533 | 161e9d3d68 | smooth tests, hard-form tests, ten rule-check files | `101 passed`, `83 passed`, `1 failed, 15697 passed, 4 skipped` (the check named below) |
| 11947481 | c3732e4065 (merge base, main of that time) | `test_no_formula_reimpl.py` | `1 failed, 28 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]` |
| 11947482 | tree of `git merge-tree` of 161e9d3d68 and main 37ea1d1fd8, no conflict, not a commit | ten rule-check files, `test_no_bare_latent_heat.py` (new on main), `test_param_collector.py`, `test_param_bounds_agree.py`, the hard-form tests | `19294 passed, 3237 skipped`, no failure |
| 11947483 | the same tree | smooth tests, both test files of `icon_nwp_util_phys` | `304 passed` |
| 11948005 | 12ba11be7e | hard-form tests with the restored one | `84 passed` |
| 11948004 | 12ba11be7e | two planted errors in the module, the tests of the cell tracks and of the profiles | unchanged `6 passed`; larger magnitude only if larger by 1.5: `test_cell_tracks[hard]` and the restored test fail; layer 2 Pa lower: only the restored test fails |
| 11948216 | 66c7a80f78 (before the second merge of main) | the two planted errors again, with the last form of the restored test | as at 12ba11be7e |
| 11948217, 11948218, 11948223, 11948220, 11948222 | 66c7a80f78 | hard-form tests; smooth tests; both with numpy's AVX-512 loops off; tests of `icon_nwp_util_phys` and `param_collector`; port against the bank | `84 passed`; `101 passed`; `185 passed`; `248 passed`; `308 arrays, 308 BITWISE, 0 differ` |
| 11948219 | 66c7a80f78 | ten rule-check files | `1 failed, 15697 passed, 4 skipped`: the check named below |
| 11948527 | fdc1849592 (merged head) | hard-form tests | `84 passed` |
| 11948528 | fdc1849592 | smooth tests | `101 passed` |
| 11948529 | fdc1849592 | ten rule-check files | `15760 passed, 4 skipped`, no failure |
| 11948530 | fdc1849592 | `test_no_undefined_names.py`, `test_no_bare_latent_heat.py`, `test_param_bounds_agree.py`, `test_federation_plan.py` | `3435 passed, 3235 skipped`, no failure; the two of `test_no_undefined_names.py` ran |
| 11948531 | fdc1849592 | tests of `icon_nwp_util_phys` and `param_collector` | `248 passed` |
| 11948532 | fdc1849592 | `--collect-only tests/atmosphere` | `13940/13994 tests collected (54 deselected)`, no error |
| 11948533 | fdc1849592 | port against the bank | `308 arrays, 308 BITWISE, 0 differ` |
| 11948534 | fdc1849592 | `inversion_level_weights` without the new arguments against main's file, 4000 random columns (3353 with an inversion, 90 with weights between 0 and 1; script `oldnew.py` in the log directory) | `BITWISE` four times: default and hard, eager and jit; control: each new argument changes the result |
| 11948535 | fdc1849592 | both test files with numpy's AVX-512 loops off | `INDICATOR ... 0.350248`, `185 passed` |
| 11948536 | fdc1849592 | oracle, against the bank | `BITWISE (588 arrays)`, `ORACLE_JOB_DONE` |

### Second merge of main

Main ee43584a76 was merged at `fdc1849592` (coordinator's permission of 2026-12-25 00:31, no conflict, no file of this scheme touched). Reason: `test_no_canonical_formula_reimpl[exner_potential_temperature]` was red on the branch
for `idealized/dcmip2008/inertio_gravity_3_2.py` and `idealized/dcmip2012/gravity_wave_3_1.py`, two files this branch does not touch. It was red on the main merged in stage B too (c3732e4065, job 11947481), and 02d0f971c6 has
repaired them on main since. All rule checks are green now.

## Evidence (stage D)

The code is that of e0de7838c4; the commits after it change this file only.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11948812, 11948813, 11948814, 11948967, 11948968 | e232038992 (end of stage C) | hard-form tests; smooth tests; ten rule-check files; port against the bank; planted changes | `84 passed`; `101 passed`; `15762 passed, 4 skipped`; `308 arrays, 308 BITWISE, 0 differ`; `54 of 54 noticed; survived []` |
| 11949005 | e232038992 | 39 planted changes of the smooth form, against the gap table (`mutD.py` in the log directory) | `38 of 39 noticed; survived ['any_is_max']`: hence the closed form 0.5 and 0.2 give 0.6 |
| 11949124 | 00bf5b6fc6 | smooth tests before round 1 | `103 passed` |
| 11949188 | 65674abae1 | gaps with the changes of round 1, the recorded table | 677 entries; `soundings` column 18 of `dursun_r` is gone, the others within 2e-12 |
| 11949237, 11949238, 11949241 | 2dc4956a81 | port against the bank; planted changes; hard-form tests | `308 arrays, 308 BITWISE, 0 differ`; `54 of 54 noticed; survived []`; `84 passed` |
| 11949239, 11949240 | 2dc4956a81 | smooth tests, in two parts | `55 passed`, `53 passed` |
| 11949242 | 2dc4956a81 | 45 planted changes of the smooth form, against the gap table | `38 of 45 noticed`; the other seven (sums of small weights, sides of the two floors, stored sunshine ratio, thin layers) are for the closed-form tests |
| 11949331 | 56d00a3eca | these seven, against twelve closed-form tests | `7 of 7 noticed; survived []` |
| 11949250, 11949251, 11949274 | 2dc4956a81 | ten rule-check files; `test_no_undefined_names.py`, `test_no_bare_latent_heat.py`, `test_param_bounds_agree.py`, `test_federation_plan.py`; CI's lint selection | `15760 passed, 4 skipped`; `3435 passed, 3235 skipped`; no finding |
| 11949252 | 2dc4956a81 | `--collect-only tests/atmosphere` | `13947/14001 tests collected (54 deselected)`, no error |
| 11949244 to 11949248 | 2dc4956a81 | float32 against float64; search for jumps and corners | see "Search for jumps and corners" |

Runs on e0de7838c4:

| job | what it did | decisive log lines |
|---|---|---|
| 11949360, 11949361 | port against the bank; planted changes | `308 arrays, 308 BITWISE, 0 differ`; `54 of 54 noticed; survived []` |
| 11949774 | port against the bank with XLA's functions and default flags | `267 BITWISE, 41 differ`, sizes as under "Round-off" |
| 11949368; 11949362 to 11949366 | hard-form tests; smooth tests in five parts | `84 passed`; `55 passed`, `7 passed`, `3 passed`, `7 passed`, `36 passed` (108) |
| 11949378; 11949379 | the same with numpy's AVX-512 loops off | `INDICATOR ... 0.350248` twice; `84 passed`; `108 passed` |
| 11949369, 11949370 | 47 planted changes of the smooth form against the gap table; the nine it cannot see against twelve closed-form tests | `38 of 47 noticed`; `9 of 9 noticed; survived []` |
| 11949371; 11949372 to 11949375 | float32 against float64; search for jumps and corners | as under "Search for jumps and corners" |
| 11949376; 11949377 | ten rule-check files; four more and CI's lint selection | `15760 passed, 4 skipped`; `3435 passed, 3235 skipped`, `CI-SELECTION-CLEAN` |

The oracle, the bank and `icon_nwp_util_phys.py` are unchanged since stage C, so jobs 11948531, 11948534 and 11948536 stand.

## UNCOVERED

Measured by gcov (`banked/uncovered.txt`). Nine executable lines never ran:
- `compute_field_lpi` :1194, :1366, :1443, :1506: four calls of `finish` (no graupel, failed allocation, wrong neighbour list). Framework.
- `esat_water` :4053, the value 0 up to 1e-6 K above `c4les` (35.86 K, IFS coefficients 32.19 K): not reachable near the ground; covered by the bank of `nwp_cape_parcel`, whose port is reused.
- `vert_integral_vec_1d` :5958, :5989-5991: heights above sea level, and rescaling to the full thickness. `compute_field_srh` uses neither; covered by the same bank.

71 branch outcomes were never taken. 60 of them are the compiler's own tests: entry code of assumed-shape and optional arguments on the
`SUBROUTINE` statements, `UBOUND` (:328), `ALLOCATE`/`DEALLOCATE` (:1364, :1365, :1504, :1505, :1541) and `MAXVAL` over an empty or NaN list (:5770). The
other eleven belong to the lines above (:1192, :1442, :4050, :5955, :5958, :5987, :5989, :5990). (Up to stage B there was a twelfth: `vert_integral_vec_1d` :5983, a mean over a layer of thickness 0. The columns of
`smooth_bands` with a model top at 3200 m take it, their upper shear layer lies above the top.)

Reached by no fixture, and not visible in the list above:
- `dursun_r` without `dursun_m` (rule D19), negative cloud or rain water in the LPI (rule D20).
- The average over neighbouring parent cells is run, but only with this harness's table, one block and one process; it is not part of the port. The stub gives every
  refinement level the same columns, so the special treatment of cells at the edge of a nest or of a limited area is not tested. In a limited area
  the parent cells between the two start levels keep a count of 0 (:1374-1379, :1404-1409); a nest has the same start level in both loops. Whoever supplies the fraction has to do this.
- Pressure that does not fall upwards in `lapserate`; more than one block; missing optional `lacc`.
- NaN and infinite inputs: ICON defines no handling, none are banked.
- For the port: where ICON's `MAX`/`MIN` operand order matters (NaN, signed zeros); pressure that rises upwards; a snow scheme without graupel (`lhave_graupel` false) in the LPI, where ICON stops the run.
- `#ifdef __LOOP_EXCHANGE` (loop order of `compute_field_omega`), OpenACC and OpenMP forms: not compiled.

## Votes (Claude / GLM / codex; majority wins)

Prompt `voteA_questions.md`, answers `voteA_codex.out` (job 11942400) and `voteA_glm.txt` (queue request `nwp_opt_diag_wind_thermo_voteA_1`) in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_wind_thermo/`.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | copy the whole routines and their callees, storage-only types, real constants and library (A) / only the inner loops (B) | A | A | A | A |
| Q2 | 16 rows, `maximize_field_lpi` not applicable (A) / other: port it too (C) | A | C | A | A |
| Q3 | LPI: column integral, updraft flag and last test with the fraction as input; whole routine run with a self-neighbour and a synthetic table (A) / integral only (B) | A | A | A | A |
| Q4 | updraft duration with the neighbours' old values as inputs (A) / leave out (B) | A | A | A | A |
| Q5 | the five cases (A) / change (B): codex keeps all five and adds inversion profiles on both sides of the REAL(4) limit and monotonic heights | A | A | B | A; codex's two additions are in |
| Q6 | NaN guard columns and single columns (A) / plain block (B) | A | A | A | A |
| Q7 | a tie counts if the output moves by more than 1e-6 relative (A) / none (B) / list bitwise-visible ones apart (C) | A | A | C | A |
| Q8 | controls `r8` and `r8k` with the literal pinned (A) / `r8` only (B) / also pin `lapse_lim` (C) | A, then C | A | C | C |
| Q9 | NaN of `srh` without shear in its own case (A) / UNCOVERED (B) | A | A | A | A |
| Q10 | `dursun_r` without `dursun_m`: not run, not offered (A) / other (B) | A | A | A | A |
| Q11 | no traces of intermediate values (A) / a traced build for `srh` and the visibility (B) | A | A | B | A |
| Q12 | keep the integer time step, show it with 22.5 s (A) / other (B) | A | A | A | A |
| Q13 | negative cloud or rain water in the LPI: not banked, documented (A) / own case (B) | A | A | A | A |
| Q14 | names of directory, job and arrays (A) / other (B) | A | A | A | A |
| Q15 | the variants as listed (A) / plus the visibility with `icalc_reff` = 101 (B) | A, then B | A | B | B |
| Q16 | every comparison bitwise with the sign of zero, no tolerance (A) / other (B) | A | A | A | A |

Choices made while building: asked with the review (prompt `reviewA1_common.md`; codex job 11942636, `reviewA1_codex.out`; GLM queue request
`nwp_opt_diag_wind_thermo_reviewA_1`, `reviewA1_glm.txt`) and S9 to S11 with round 3.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| S1 | seeds 41, 42, 43 and 31, 32 (32 for `calm_wind`), ranges as in `random_state` (A) / change (B) | A | A | A | A |
| S2 | closed form of the visibility in ice fog to 1e-15 relative (A) / other (B) | A | A | A | A |
| S3 | `r8`: visibility within 1.25 times the relative difference of the two logarithms (A) / other (B) | A | A | A | A |
| S4 | updraft fraction recomputed in numpy as a check of `lpi_env` (A) / drop (B) | A | A | A | A |
| S5 | non-finite outputs only in `srh` of `calm_wind`, at exactly the three columns without shear (A) / other (B) | A | A | A | A |
| S6 | `thresholds` as first built (A) / move the 10 km level into its layer and put clear-sky irradiances inside the narrow ramp (B) | A, then B | A | B | B |
| S7 | `MAX`/`MIN` operands from a second object compiled with `-g`, instructions checked to be identical (A) / other (B) | A | A | A | A |
| S8 | bank inputs and final outputs only (A) / other (B) | A | A | A | A |
| S9 | at least three columns strictly inside every sunshine ramp; the bank has 3, 5, 3, 5 (A) / other number (B) | A | A | A | A |
| S10 | settings of `alt` and the time step 360 s of `free_random` as banked (`set_*`) (A) / change (B) | A | A | A | A |
| S11 | inconsistent single-field changes and time steps: documented, not changed (A) / change the fixtures (B) | A | A | A | A |

### Stage B

Prompt `voteB_questions.md`; asked together with review round 1: codex job 11943124 (`reviewB1_codex.out`), GLM queue request `nwp_opt_diag_wind_thermo_reviewB_1` (`reviewB1_glm.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| P1 | one new module `icon_wind_thermo_diagnostics.py` beside `icon_cape_parcel.py` (A) / other (B) | A | A | A | A |
| P2 | fifteen functions as in the table above (A) / other (B) | A | A | A | A |
| P3 | config = ICON's four namelist settings with ICON's defaults; heights, pressures, thresholds, time steps are arguments without defaults (A) / other (B) | A | A | A | A |
| P4 | an unknown ceiling or visibility variant, `kstart` outside the column, incomplete optional inputs raise (A) / act as in ICON, which does not check (B) | A | A | A | A |
| P5 | the arrays passed say which hydrometeors exist and whether the totals hold precipitation (A) / ICON's scheme numbers as settings (B) | A | A | A | A |
| P6 | the sunshine function always returns its three fields (A) / options (B) | A | A | A | A |
| P7 | omega on all levels, no level range (A) / add it (B) | A | A | A | A |
| P8 | updraft flag and mask are booleans, level numbers 0-based (A) / other (B) | A | A | A | A |
| P9 | the updraft duration counts whole seconds, as ICON (A) / other (B) | A | A | A | A |
| P10 | lapse rate: the lowest layer that brackets the pressure (A) / the highest (B); the same for pressure falling upwards | A | A | A | A |
| P11 | reuse `icon_vertical_integral` although its `MAX` has the operands in the other order (A) / write the loops again (B) | A | A | A | A |
| P12 | the sum of the LPI is a scan inside the function (A) / make an existing private helper public (B) | A | A | A | A |
| P13 | largest old duration with `jnp.maximum` (A) / ICON's operand order (B) | A | A | A | A |
| P14 | compare all 22 outputs bitwise, eager and jit, no tolerance; the neighbour average in the script, fed with the port's flag (A) / other (B) | A | A | A | A |
| P15 | load `glibc_hook`, `bitwise`, `describe` from the merged script of `nwp_cape_parcel` (A) / copy them (B) | A | A | A | A |
| P16 | 54 planted one-operation changes, each with exactly the outputs that must notice it (A) / other (B) | A | A | A | A |
| P17 | closed-form tests to 1e-12 relative, no absolute tolerance, exact for heights taken from a level; 1e-12 between batch shapes; 1e-8 for the fog visibility (A) / 1e-12 there too (B) | A, then B | A | B | B |
| P18 | the ceiling's scan starts from the lowest layer (A) / other (B) | A | A | A | A |
| P19 | a level number of a column without shallow convection is replaced by 0 before the lookup (A) / other (B) | A | A | A | A |
| P20 | a sixth banked case, `low_start` (A) / other (B) | A | A | A | A |

Asked with review rounds 2 and 3 (codex jobs 11943302 and 11943693; `reviewB2_glm.txt`, GLM queue request `nwp_opt_diag_wind_thermo_reviewB_2`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| P21 | a column of three levels: lapse rate 0, as ICON's empty search gives (A) / raise (B) | A | A | A | A |
| P22 | `icon_w_ctmax` as a scan in ICON's order, for the sign of a zero (A) / `jnp.max` (B) | A | A | A | A |
| P23 | `kstart` has no default (A) / default 0 (B) | A | A | A | A |

### Stage C

First vote, before the code was written: prompt `voteC_questions.md`; codex job 11944018 (`voteC_codex.out`), GLM queue request `nwp_opt_diag_wind_thermo_voteC_1` (`voteC_glm.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | five widths: temperature 0.1 K, comparison 0.01, limiter 0.01, presence 1e-9 kg/kg, wind 0.01 m/s (A) / wind 0.1 m/s (B) | A | A | A | A |
| C2 | one-sided `MAX`/`MIN`, exact at a tie (A) / symmetric `max_rel`, `min_rel` (B) | A | A | A | A |
| C3 | ceiling: weighted mean, the rest on ICON's height for "no cloud base" (A) / "none" as a flag (B) | A | A | A | A |
| C4 | inversion: -99.99 is a flag, never mixed into a height (A) / mix (B); codex: A jumps when the last candidate disappears | A | A | B | A, the jump is documented |
| C5 | base of the entrainment zone: optional argument of the existing `inversion_level_weights` for joint weights (A) / marginal weights (B) / a second search (C) | A | A | A | A |
| C6 | updraft flag and mask are weights in the smooth form (A) / always booleans (B) | A | A | A | A |
| C7 | LPI of a partly counted layer: the mean times the weight that there is a layer (A) / other (B) | A | A | A | A |
| C8 | roots of the LPI: bridge where ab/(a+b)**2 < 0.01 (A) / narrower (B) | A | A | A | A, replaced after the measurement, see C18 |
| C9 | lapse rate: change of layer over 1 % of the layer, fade to 0 above the model top and for two equal heights (A) / leave the corners (B) | A | A | A | A |
| C10 | storm motion: the 7.5 m/s times a step in the shear (A) / other (B) | A | A | A | A |
| C11 | sunshine: sun position exact, ICON's sine ramp unchanged, net flux a comparison, first ratio over 1 % of the time step (A) / other (B); codex: quintic step, a cubic one times the ratio has a slope at 0 | A | A | B | A; the ratio is cut to 0..100 before the step, so the slope at 0 is 0 (C19) |
| C12 | x**b at 0 times a step over 1e-9 kg/kg, for the column water 1e-9 of the air mass (A) / other (B) | A | A | A | A |
| C13 | a seventh banked case with two columns per switch (A) / the six cases (B) | A | A | A | A |
| C14 | `config` last, with the default (A) / keyword without default (B) | A | A | A | A |
| C15 | no trainable parameter in `__param_spec__` (A) / other (B) | A | A | A | A |
| C16 | denominator floors 1e-20 and 1e-7: the same smooth limiter, no band column, since no output shows them (A) / hard (B) | A | A | A | A, replaced after codex's review in stage D, see V5 |
| C17 | clipped ramps rounded over 1 % of the ramp, snow melting too (A) / melting over 0.1 K (B) | A | A | A | A |

Second and third vote, after the measurements: prompts `reviewC1_*.md`, `reviewC2_*.md`, `reviewC3_*.md`; codex jobs 11945145, 11945376, 11945772; GLM queue requests `nwp_opt_diag_wind_thermo_reviewC_1` (`reviewC1_glm.txt`, on
the code of round 2) and `_3` (`reviewC3_glm.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C18 | roots of the LPI (replaces C8): bridge where the factor is below 0.01, share below 1e-4 (A) / share below 0.01 (B, changes nearly every column with lightning, up to 22 J/kg) | A | A | A | A |
| C19 | sunshine ratio cut to 0..100 before the step (A) / a quintic step in addition (B) | A | A | A | A |
| C20 | maxima beside a stored 0: largest w over an absolute 1 cm/s; maxima by magnitude keep the relative band, the point 0, 0 documented (A) / absolute widths for them too (B). First asked with a relative band for w too, codex then B | A | A | A | A |
| C21 | sine at the zenith set to `cosmu0`, same value (A) / leave the infinite slope (B) | A | A | A | A |
| C22 | negative cloud plus rain water adds 0 (A) / NaN as in ICON (B) | A | A | A | A |
| C23 | `MAX(ice, 0)`, `MAX(snow, 0)`, `MAX(graupel, 0)` stay hard (A) / smooth (B). First asked with the lowest cover included, codex B for that one: it has the slope 1 at 0 now | A | A | A | A |
| C24 | names `wind_width_m_s`, `ICON_WIND_THERMO_DIAG_HARD_LIMIT`, `inversion_only` (A) / others (B) | A | A | A | A |
| C25 | test settings: recorded gaps 1e-6 relative + 1e-12, gaps below 1e-12 not stored; `check_grads` order 1, both modes, step 1e-8, 1e-5 absolute, 1e-4 relative, heights and sun fixed; a switch is visible from 1e-6 (visibility under the limiter 1e-5) in value and derivative; jit equals eager to 1e-12 (sunshine 1e-11) + 1e-14; bands a million times narrower to 1e-9; closed forms to 1e-10 (A) / others (B). codex first B: add tests at 0 and in float32, both added | A | A | A | A |
| C26 | band columns: seed 33, 0.3 and 0.7, 0.15 and 0.4 for 98.2 %, 59 and 92 Pa for the two close pressures (A) / others (B) | A | A | A | A |
| C27 | height limits of the inversion search exact through a second optional argument `exact_heights` (A) / blurred and documented (B) | A | A | A | A |
| C28 | bands of the humidity, cover and duration maxima: 1 % of 100 %, of 1, of the time step (A) / relative plus a floor (B) / relative, corner documented (C) | A | A | A | A |
| C29 | concentrations and the condensate without precipitation keep the relative band, a function with slope 0 at 0 follows (A) / absolute (B) | A | A | A | A |
| C30 | tolerances at 0: 1e-4 (cover), 1e-3 (humidity, duration), steps 1e-8, 1e-9, 1e-6; closed forms of the largest w 1e-10; exact equality for the heights; float32 on two cases (A) / others (B). codex: tolerances as they are, add the overflow case, added | A | A | B | A with codex's case |
| C31 | band columns of the three at 0.3 and 0.7 of the new bands (A) / others (B) | A | A | A | A |
| C32 | roots of the LPI from the product of the shares for all shares (A) / other (B); prompt `reviewC4_*.md`, codex job 11946160, GLM request `_4` | A | A | A | A |
| C33 | the tolerance 1e-3 of C30 is of the size of the slope vector, not of each component: along an argument with slope 0 only the curvature of the band is left, 8e-6 of the slope (A) / other (B) | A | A | A | A |

Fifth vote, on choices that had been made without one: prompts `voteC5_codex.md` and `voteC5_glm.md`; codex job 11947492 (`voteC5_codex.out`), GLM queue request `nwp_opt_diag_wind_thermo_voteC_5` (`voteC5_glm.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C34 | planted change `ceiling_accumulated` (variant 2 fed with the plain cover) in the place of `ceiling_total_tie`, which became the same edit as `ceiling_tie` when both variants got one comparison (A) / 53 changes (B) | A | A | A | A |
| C35 | two closed-form tests of stage B moved out of the smoothing bands, helicity 59 to 58 m2/s2 and a pressure to the middle of its layer (A) / in addition the old inputs for the hard form (B): without them two checks close to a threshold were lost | A, then B | A | B | B, `test_hard_form_close_to_a_threshold` |
| C36 | w placed 0.0642 and 0.0984 of its band below 0.5 m/s, so that the share (1 + x)/4 lies 0.30 and 0.68 of its band below 0.5 (A) / other values (B) | A | A | A | A |
| C37 | columns added to `thresholds` in stage A: clear-sky irradiances 119.998, 120.0, 120.003 and 171, 185, 200, 222, 229 W/m2, all inside the ramps 120 +- 0.005 and 200 +- 30; w = 0.5 m/s and one ulp less in the dry cell beside a storm; third wind-shear height 11625 m instead of 6000 m (A) / other values (B) | A | A | A | A |

The prompt called some irradiances of C37 "beside" the ramp; codex corrected this from the code.

### Stage D

Prompts `reviewD1_votes.md` (inside `reviewD1_codex.md`, `reviewD1_glm.md`) and `reviewD2_votes.md`; codex jobs 11949129 and 11949220 (`reviewD1_codex.out`, `reviewD2_codex.out`), GLM queue requests `nwp_opt_diag_wind_thermo_reviewD_1` and `_2`
(`reviewD1_glm.answer.txt`, `reviewD2_glm.answer.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | maxima by magnitude with a change of sign: keep the form, correct the record ("maxima never fall"), test it (A) / another form (B) | A | A | A | A |
| V2 | test tolerances not voted before: limiter 1e-14 relative with limits 5 and 3, both corners of a ramp 1e-12 relative + 1e-16, its slope 1e-9 absolute; largest w 1e-10 + 1e-16; slope at a cover of 0 at least 1e3 m; exact height limits, weight to 1e-12; weights of the base to 1e-10 (was 1e-6); sun in the zenith against a cosine 1e-12 smaller 1e-9 (A) / change (B) | A | A | A | A |
| V3 | settings of the single-condition columns that no vote named, as banked (A) / change (B). Base column: 750 m layers, 288 K - 6.5 K/km, 30 % humidity, u = 5 + z/1000, v = z/5000 m/s. Storm level at 3375 m: w 5 m/s, cloud water 1, graupel 2, ice 0.5, snow 0.5, hail 1, liquid on graupel and hail 0.1 g/kg. Covers 0.4 + 0.4, second cloud 0.9. Vorticity 0.01 1/s with w 5 m/s below 7.5 km. Fog 0.1 g/kg ice or 0.2 g/kg water; snow 0.2 g/kg; humidity 20 g/kg. Pressure ladders 300 + 10 j, 500 + 26 j, 600 + 26 j hPa. Inversions at 10 and 20 times the limit on 200 m layers, or +30, +30, +22.5 K. Kinks of 3 and 2 K at the level of a pressure; 15 m/s at one level, 3 m/s below it; stored durations 100 and 1000 s. Traces beside 1e-6 kg/kg of ice fog or 0.1 g/kg of rain | A | B: "no banked column has w >= 10 m/s". There is one with exactly 10 m/s and three just below (`w = 10`, `w = 10 -ulp`, `updraft of 10 m/s:0.3` and `:0.7`), and the random storms reach 30 m/s | A | A |
| V4 | planted changes of the smooth form are judged by the gap table with its tolerance, those it cannot see by closed forms (A) / other (B) | A | A | A | A |
| V5 | guards of the two denominators smooth over the last 1 % BELOW the floor, so the denominator is never below the sum and the charge at most 1; replaces C16 (A) / other (B) | A | A | A | A |
| V6 | weight that any level counts: sum of the weights "first from the ground up" (A) / 1 minus the product, which float32 loses below 6e-8 (B) | A | A | A | A |
| V7 | the stored relative sunshine, a result of this function, is cut exactly to 0..100 at the default (A) / smooth cut, documented (B) | A | A | A | A |
| V8 | lapse rate at the default in float32: a logarithmic layer thickness of 0 replaced by 1 (A) / logarithms from `log1p` of the relative pressure difference (B) | A, then B | A | B | B |
| V9 | settings of the new tests: floors at 0.3 and 0.7 of the band and 1 % above the floor, with ice 1.4e-15, graupel 1e-3 kg/kg, w 10 m/s, 260 K, covers 1e-7 over 5e-8; charge at most 1 + 1e-12 at 41 points within +-5 %; closed forms 1e-10; `check_grads` step 1e-6, 1e-5 absolute, 1e-4 relative, slope above 1e-3. Night: ratios 0, 0.5, 99.5, 100 kept exactly with slope 1, -3 and 103 cut. float32: a cover 2**-20 above 1/2, slope to 1e-4; pressures 65536 and 65536.0078125 Pa, value to 1e-5. Vorticity 0.01, -0.0101, 0.005 1/s. Weights 0.5 and 0.2 give 0.6. Derivatives of omega, shear and convection height to 1e-10 (A) / three more inputs (B) | A | A | B: the thin layer itself, a ratio at night with 0.3 s of clear-sky sunshine, a mask of 1.5e-8 | A, and the first of codex's inputs (value to 1e-5); the other two are answered in the review record |
| V10 | lapse rate at the default: the band in which a layer takes the layer above in part is at most the thickness of the layer above (A) / 1 % of the layer always, documented (B) | A | A | A | A |
| V11 | a pressure so small (below 3e-34 Pa beside 1e5 Pa) that the ratio of the pressure below it to this one overflows float32: documented (A) / guarded (B) | A | A | A | A |
| V12 | weights in float32: `_any` and `_lowest` return a single weight of 2.7e-8 exactly (A) / another value or a tolerance (B) | A | A | A | A |
| V13 | thin layer in float32: pressures 65536, 65536.0078125, 75000, 85000, 92500, 100000 Pa, temperatures 255, 256, 265, 275, 280, 285 K, heights 3501, 3500, 2400, 1400, 700, 100 m; sought 70000 and 80000 Pa (against the hard form), 65536.0078125 and 75000 Pa (in the thin layer), 65584 and 75000 Pa (just below it); each to 1e-5 relative (A) / other (B) | A | A | A | A |
| V14 | layer far below the pressure sought in float32: pressures 0.0005, 0.002, 65536, 75000, 85000, 92500 Pa, the same temperatures, heights 60, 50, 3.5, 2.4, 1.4, 0.7 km; sought 0.001 and 70000 Pa; closed form to 1e-5 relative, finite derivatives (A) / other (B) | A | A | A | A |
| V15 | guard of `icon_lapse_rate` at the default: a layer whose upper edge is not above the pressure sought puts 0 into `log1p`, its weight is 0; a divisor that is not used is replaced by 1 throughout the module (A) / a clip or a small floor (B) | A | A | A | A |
| V16 | inputs of the closed-form tests of the default (1e-10, C25) that no vote named. Limiter at 0, 0.3, 0.7, 1 of the band; first values of a maximum -1e-30, 0, 1e-30, 2; largest w -0.02, 0, 0.003, 0.01, 5 m/s; traces at 0.3 and 1 of the band, exponents 1, 0.75, 0.4; partly true tests 1, 0.5, 0.25, 0 / 0, 0.2, 0, 0 / 0 on 40, 30, 20, 10; ceiling and lightning index at 0.3 and 0.7 of the band, second cover 0 or 0.9, water 2 g/kg, w 4 m/s, index 7 J/kg, shares 0.4 and 0.6; liquid water -1e-9 kg/kg in the upper twelve levels; w at 0.3 of its band below 10 m/s, stored 40 s, step 22.5 s; jets of 6 and 12 m/s without shear, then 0.003 m/s; an inversion at 0.3 of its band; cover 0.505 beside covers of 0; w 11 m/s, 300 K, 900 hPa for the slopes at 0; float32 traces 2e-19, 1.3e-14, 2e-3 kg/kg at 260 K, w 10 m/s, 500 m; cosine of the sun's zenith angle 1, 0.9, -1 (A) / other (B) | A | A | A | A |
| V17 | inputs of the closed-form tests of `test_icon_wind_thermo_diag_oracle.py` (1e-12, P17). 24 layers of 500 m, 300 K - 6.5 K/km, scale height of the pressure 8 km; w 2, 4, -4, 0.4 m/s, water 2 g/kg, shares 0.4, 0.5, 1; covers 1, 0.8, 0.3 and 0.4 + 0.4; vorticity 0.01 1/s, layer 2 to 5 km, stored 58 and 61 m2/s2, ground at 1800 m; durations 40 and 90 s, step 22.5 s; 800, 200, 220 W/m2 of direct sun; shear 2e-3 and 4e-3 1/s; 500/850, 990/999, 1/850 hPa; ice fog of 0.1 g/kg, snow and rain 0.02 and 0.03 g/kg, inversion of 10 K; mixed layers up to 1.5, 2.5, 3.5, 20 km under 15 K (A) / other (B) | A | A | A | A |
| V18 | settings of the probes cited above. Search for jumps: 2001 points on -1..1, seeds 11 to 14 (hard-form control: 2), relative amplitude 3 % (temperature), 2 % (pressure), 5 % (density), 0.7 for winds, water and covers; the 4 steepest intervals per element, at most 160 per output, from 1e-3 of the range on; eight cuts into 16 parts; reported if the last two took less than a factor 3 and more than 1e-9 of the range is left. float32 against float64: seed 5, relative directions 0.2 to 1 with random sign, a derivative differs from 1 % on (floor 1e-3 of the value). Planted changes of the smooth form: 1e-6 relative + 1e-12, as in the test (A) / other (B) | A | A | B: name the rest of the settings | A, completed by V22 |
| V19 | wording of V11: it is the ratio of the pressure below to the tiny one that overflows (A) / other (B) | A | A | A | A |
| V20 | the remaining literal inputs of `test_icon_wind_thermo_diag_smooth.py`. Negative widths -0.1 on columns of five levels (pressures 200 to 1000 hPa, half levels 5 to 0, step 20 s, solar constant 1361, threshold 200, ramp 60 W/m2). Floors: levels at 1250 and 500 m. Night: cosine -0.2, 1000 hPa, column water 20 kg/m2, step 60 s, threshold 120, ramp 0.01 W/m2. Ceiling in float32: levels at 11000 and 1000 m. Checks without a size: positive index and cloud-water slope of the float32 traces, some slope not 0 for temperature and pressure in the thin layer, finite slopes. Exact height limits: levels every 200 m from 301 to 2701 m and at 101, 60, 20 m, +40 K above 200 m, +60 K above 1200 m, blurred weight step(1/2.01). Weights of the base: 16 layers of 200 m, 300 K, the upper eleven warmer by 1.003/0.997 of the limit. Without a switch: w -3 to 5 m/s, density 0.3 to 1.2 kg/m3, shear of sin(z) in the direction z at 100, 1000, 6000, 11750 m, convection index 7, types 2 and 1. Sun: net 900 W/m2, 1000 hPa, 20 kg/m2, step 60 s, threshold 900, ramp 600 W/m2 (A) / other (B) | A | A | A | A |
| V21 | the remaining literal inputs of `test_icon_wind_thermo_diag_oracle.py`. Density 0.5 kg/m3; a column 80 K warmer; index 7 J/kg; covers at levels 3, 10, 20, then 10 and 12, scaled by 0.1, start at level 11, 16 km for no cloud of variant 2; convection levels 4, 4, 99, types 2, 1, 0; 1e9 1/s where the helicity layer must not reach; stored vorticity 0.001 and 0.02, w growing by 1 m/s per level, stored 0 and 30 m/s; signed zeros at levels 10 and 12, stored -2; sunshine: stored 100 s, 50 s, 30 %, net 400 and 0, upward a tenth, diffuse 40 and 340 W/m2, cosine 0.5 and -0.2, column water 20 kg/m2, step 60 s, threshold 200, ramp 60 W/m2, scaling 1.1; shear at 100, 1000, 6000, 11750, 20000 m over ground at 300 m; helicity to 1 and 3 km, mean wind to 6 km, layers of 500 m at 250 and 5750 m; pressures 1 Pa below the top level and in the middle of a layer; visibility: wind 5 m/s, density 1, cosines 0.5, -0.1, 0.05, grid-scale condensate 0 and 0.3 g/kg, theta 300 K, level 11 from the ground; batch shapes: first two columns of `soundings`, helicity 2 to 8 km, updrafts above 40 s, step 20 s, start at level 3; rejected: start level -1 and 24, half of a pair of optional inputs, three usable levels or fewer, variant 3 of the ceiling, 0 of the visibility, 3 without its level, saturation type 3 (A) / other (B) | A | A | A | A |
| V22 | V18 completed from the scripts: 1 % for the Exner pressure; temperature, pressure, density and Exner vary by one random number per column plus 0.05 of one per level, the others by one per column plus one per level; non-negative fields through their square root in units of 0.02 (water) and 5; for corners the scale is the largest derivative; the derivative floor in float32 has 1e-30 added; planted changes of the smooth form are judged on `smooth_bands` and `free_random` (A) / other (B) | A | A | A | A |
| V23 | what is left in the two test files, as committed in 1cc8416e7e. Exact equality where the smooth form returns an operand itself (`_max(a, b) == a`, `_max(a, a) == a`, `_max(0, -1) == 0`, first value of a maximum with slope 1, weight 0 without any true test); at least one slope not 0 for temperature and for pressure in the float32 thin layer; float32 gradients on `calm_wind` and `smooth_bands`, where `lpi_env` and `srh` may be float64; slope at a cover of 0 greater than 1e3 m (V2 says at least), variant 2 of the ceiling, levels 23 and 15; equal zeros: step 20 s, cosine 0.5; rejection of negative widths: helicity bounds 0 and 3 m, lapse rate 500/800 hPa, storm-relative helicity arguments (1,), 4, 1, 3, 1, cosine 0.5; presence scale 1000; background wind 5 m/s of the jets; updraft of 10 m/s at level 5, neighbours' durations 0, 90, 20 s; wind 3 m/s + 2e-3 z; cloud water 0.05 g/kg plus the rain; 3 K/km above the inversion; neighbours' durations of the batch test from the stored helicities; every other literal input that no vote names one by one (level numbers, array sizes, case names). Inputs only: every tolerance, bound and seed is named in a vote (A) / change (B) | A | A | A | A |

V12 to V23 were asked after the first audit of stage E, which found settings of the float32 test, and the guard of V15, in no vote. V12 to V19: prompt `voteE_questions.md`; codex job 11950033, `voteE_codex.out`; GLM queue request
`nwp_opt_diag_wind_thermo_voteE_1`, `voteE_glm.answer.txt`. V20 to V22, asked because codex named what the first list had left out: prompt `voteE2_questions.md`; codex job 11950036, `voteE2_codex.out`; GLM queue request `_2`,
`voteE2_glm.answer.txt`. V23, what both still named: `voteE3_questions.md`, codex job 11950049, `voteE3_codex.out`; GLM queue request `_3`, `voteE3_glm.answer.txt`. They confirm what the code and the tests already do; nothing was changed because of them.

### Closing list of choices

- VOTED (Claude, GLM, codex; the picks are in the tables above): Q1 to Q16, S1 to S11, P1 to P23, C1 to C37, V1 to V23.
- ASKED (coordinator): the scope (vote Y7), the two merges of main, the two optional arguments of `inversion_level_weights`.
- UNASKED: none.

Reviews of the smooth form in this stage (the adversarial review of the final head is stage D):

| round | reviewer | commit | verdict | findings and what was done |
|---|---|---|---|---|
| 1 | codex, job 11945145 | eabd6f3414 | FIX | corner of the largest w at a stored 0; slope at a cover of 0; blurred height limits of the inversion search; scalar input of `icon_lpi_environment`; 0 times infinity in float32; tests blind at 0; unit of `presence_width`. All held, all fixed |
| 1 | GLM | 5d99a7887e | FIX | depth threshold of the LPI "if it is a real threshold": it is 1e-30 m, ICON's guard against 0/0, now said in the code; band of the lapse rate is 1 % of the layer, now in the docstring; wording on `qc + qr` |
| 2 | codex, job 11945376 | 582073cc29 | FIX | corners at two humidities of 0 and at stored durations of 0; claim on a cover of 1 too broad. All held, all fixed |
| 3 | codex, job 11945772 | 3f26a7e34f | FIX | float32 overflow in the roots of the LPI at traces of 2e-19. Held; the roots are taken of the shares now |
| 3 | GLM | 3f26a7e34f, three functions | SHIP | asks that the branch not taken in `positive_part_rel` be safe at 0/0: `core.smooth._unit_ramp` divides only inside the band, and finite gradients at a cover of 0 and without condensate are in the tests |
| 4 | codex, job 11946160, and GLM | 98a32fb04c, the changes of round 3 | SHIP, SHIP | none |
| 5 | codex, job 11947492, and GLM | 161e9d3d68, test choices only (votes C34 to C37) | FIX, SHIP | two hard-form checks close to a threshold had been lost: restored |
| 6 | codex, job 11948006, and GLM (request `nwp_opt_diag_wind_thermo_reviewC_6`, `reviewC6_glm.txt`) | 12ba11be7e, the restored test and this record | SHIP, SHIP | GLM: "default differs from the hard form" is also true for NaN. Held, the test asks for a value between the two sides now. codex: a linear profile cannot show a wrong interpolation. True for this test; the bank shows it (planted change `lapse_linear`: `not bitwise: lapserate`). codex: docstring for three levels, corrected. GLM: the ban on a second merge might hold for stage C only. Settled by the coordinator, who allowed it on 2026-12-25 |

## Review record (stage A)

Round 1, commit 974215c6a6. codex (job 11942636): FIX. GLM (`reviewA1_glm.txt`, it saw the wrapper, the fixtures and part of the rules): FIX.

| finding | outcome |
|---|---|
| codex 1: the 10 km level lay outside its layer | HELD. Moved to the third level; `fixtures.make` refuses a full level outside its layer |
| codex 2: the updraft flag at exactly 0.5 m/s was not observable, the integral hid it | HELD. Eight columns: a dry cell beside a storm decides whether the storm keeps its LPI |
| codex 3: the `r8` gate accepted any inversion height in the designed column | HELD. It must get exactly the heights of its twin above both limits; a planted wrong height is rejected |
| codex 4: the stub ignores the different start levels at the edge of a limited area | HELD as a limit of the harness, see UNCOVERED |
| codex 5: no clear-sky irradiance inside the 0.01 W/m2 ramp | HELD. Three elevations found by bisection; the job counts the columns inside every ramp |
| codex 6: operand order of two humidities and four durations not resolved | HELD, stated in rule D6; it cannot have an effect |
| codex 7: coverage and operand lists were not gates | HELD. The banked lists must be those of the run |
| codex 8: `Cimax**1.0` is not a `pow` call | HELD. The job counts five `pow` calls in the visibility; rule D5 corrected |
| codex 9: searches are half-open, 0 at the top full level | HELD. Rule D22, two ties |
| GLM 1: `k950` should use heights above sea level | refuted: `hag = z_mc - topography_c` (`mo_nwp_phy_init.f90:1370`) |
| GLM 2: negative hail is not cut | refuted: `MAX(qg + qh, 0)` (:1277); rule D20 now says so |
| GLM 3: configuration left over from the previous call | refuted by grep: the LPI reads `lhave_graupel`, `l2moment`, `inwp_gscp`, the visibility `lhave_graupel`, `icpl_rad_reff`, `icalc_reff`; the wrapper sets exactly these |
| GLM 4: `omega` never runs without its optional levels; `esat_water` guard | refuted: the first of the two calls passes none (`oracle_omega(0, 0)`); the guard is covered by the bank of `nwp_cape_parcel` |
| GLM 5: `lhave_graupel` true with scheme 2 is impossible | refuted: `CASE (2) ... lhave_graupel = .TRUE.` (`mo_atm_phy_nwp_config.f90:362-364`) |
| GLM 6, 7: time steps that are not multiples; derived fields not computed again | true and without effect; written under "Fixture design" (vote S11) |
| GLM 8: `low_ent_zone` might be read before it is written | refuted by the source: the routine only assigns it (:6377, :6380) |

Round 2, commit 857ba79993. codex (job 11942730, `reviewA2_codex.out`): FIX, four points, all HELD and corrected: rule D22 named the wrong layer for a value exactly on a level (both searches take the
layer above it); the `r8` gate compared numbers, now whole arrays bitwise; the count of 0 at the edge holds for a limited area only; the sunshine columns are inside and outside the ramps, not on
their edges.

Round 3, commit b346691234. codex (job 11942845, `reviewA3_codex.out`): "Four documentation defects. No bank or gate changes required"; all four HELD and corrected in this file: `thresholds` columns with a
storm change several fields; `out_omega_sub` is NaN outside its levels; ICON does combine the fields of vote S11; negative liquid water gives NaN only where the solid factor is positive.
GLM (queue request `nwp_opt_diag_wind_thermo_reviewA_3`, `reviewA3_glm.txt`; it saw a summary of the outcomes, not the files): SHIP, "No open defect meets the bar of a wrong banked reference or a useless gate". It
called the first argument against its finding 8 weak (finite results do not prove that a field is not read); the table now cites the source.

Round 4, commit fa30925bbd. codex (job 11942854, `reviewA4_codex.out`): the four corrections are right; one point, the number of functions in HANDOFF (fifteen, not fourteen), corrected.

## Review record (stage B)

Round 1. codex on commit fe2ec6e812 (job 11943124): FIX. GLM on the same module, pasted with ICON's loops (`reviewB1_glm.txt`; it did not see the bank, the comparison script or the tests): FIX.

| finding | outcome |
|---|---|
| codex 1: `icon_lapse_rate` raises for three levels, ICON gives 0 | HELD, returns 0, tested (vote P21) |
| codex 2: of two equal maxima `jnp.max` does not keep ICON's sign of zero | HELD, scan in ICON's order, tested with +0 and -0 (vote P22) |
| codex 3: the inversion search needs four levels and `kstart` at most `nlev - 4` | HELD, documented; the refusal is tested |
| codex 4: a Python number for `z_sfc` or `k950` fails | HELD, accepted now, tests pass numbers |
| codex 5, GLM 1: `qhl` without `qgl` is silently dropped | HELD, raises |
| codex 6: the test of the precipitation removal could not fail | HELD. Rain and snow in the totals, and a case with the grid-scale amount as the floor |
| codex 7: the test accepted any base of the inversion | HELD. Exact heights for inversions at 1500 and 2500 m |
| codex 8: `k950` is a level by height, not by pressure | HELD, docstring |
| codex 9: wrong indices in the batch test | HELD |
| GLM 2: the other namelist variants might not be banked | refuted: every case runs ceiling 1 and 2 and six visibility settings (variants 1, 2, 3); `alt` has the IFS saturation coefficients (`fixtures.ICON_SETTINGS`) |
| GLM 3: signs of the reflected and the diffuse flux not stated; `p_sfc` misleading | HELD: stated; the argument is `p_lowest` now |
| GLM 4: default 0 of `kstart` | HELD, no default (vote P23) |
| GLM 5: operand order of `MAX`/`MIN` differs from the source | refuted: the order is that of the object code (`banked/minmax_sites.txt`, rule D6), not of the source |
| GLM 6: limits hit exactly are not tested | refuted: the case `thresholds` has fifteen such ties, all ten that GLM names among them; fourteen `*_tie` mutants are noticed there |
| GLM 7: ICON might compare with a rounded literal for -20 C | refuted: the source subtracts 20 from `tmelt` (:1197); tie "T = tmelt-20" |
| GLM 8: `qg` None is allowed in the visibility only | HELD, docstring: the LPI always needs graupel |
| GLM 9: `inversion < nlev` | refuted: ICON's own test (:6375) |
| GLM 10: outputs expected of a mutant were recorded from runs | HELD as a remark: the comment above the table says so; by the data flow no other output can move |

Round 2. codex on commit 85b45bfbb8 (job 11943302): FIX, two points in the tests and one in a docstring, all HELD: the batch test took the incoming helicity of another layer; the visibility
test gave a `k950` that ICON would not choose on its grid, and no test saw the haze factor under an inversion (now 45 km instead of 90 km for 10 K); the height 540.3130233 m was rounded.

Round 3. codex on commit ea3de3de93 (job 11943693, `reviewB3_codex.out`): no finding on the module or the tests; FIX for five statements of the record, all HELD and corrected: D12 has no fixture that
could tell; negative liquid water gives NaN only with solid water; the cut-off of `esat_water`; "bit for bit" does not compare the bits of a NaN; "below 10 km" includes 10 km.
GLM (`reviewB2_glm.txt`; it saw the changed functions but for `icon_visibility`, the closed-form tests and the record of that commit): SHIP, "No real defect in code, tests, or record".

Round 4. codex on commit c1f5008537 (job 11943754, `reviewB4_codex.out`): SHIP. The module, the tests and the comparison script are those of 574e6cd6fb; later commits change this file and the JSON only.
## Review record (stage D)

Codex and GLM on the whole branch. Prompts and answers `reviewD<n>_*` in the log directory.

Round 1, commit 00bf5b6fc6. codex (job 11949129): FIX. GLM (`nwp_opt_diag_wind_thermo_reviewD_1`, the whole module code, not the tests): FIX.

| finding | outcome |
|---|---|
| codex 1: with 5e-21 kg/kg of cloud water and of solid water the smoothed floor 1e-20 falls below their sum, the charge exceeds 1 and the index w**2 (100.25 for 100 J/kg) | HELD. The floors are smooth from below now (vote V5), test of the closed form, the bound and the derivative |
| codex 2: float32 loses weights below 6e-8 in `1 - prod(1 - hit)`: no derivative in the first 1e-4 of a band of the ceiling | HELD. `_first` gives the weights, their sum is the weight that there is one (vote V6), test |
| codex 3: the floor 1e-7 of the ceiling is visible in double precision | HELD, as 1. "No output shows them" of vote C16 was wrong |
| codex 4: two pressures with the same float32 logarithm: NaN through an unused layer | HELD, see round 2, test |
| codex 5: at night a stored relative sunshine of 0.5 % shrinks to 0.375, 0.229 % call after call | HELD. The old ratio is cut exactly (vote V7), test. The recorded gap of one column (`soundings` 18, 0.126 points) is gone, the other 677 are unchanged to 2e-12 |
| codex 6: `atol` without `rtol=0` | HELD |
| codex 7: 6.03e-11 s is not within 6e-11 s | HELD, 6.1e-11 |
| GLM 1: the base of the inversion holds the weight of "none found" | refuted: with `inversion_only` the weights of the base are joint with "an inversion is found" and sum to that weight, and the last level is the base that never moved up, ICON's start value (`test_weights_of_the_base_given_an_inversion`). GLM saw a summary of the helper that did not say this |
| GLM 2: NaN derivative of the wind shear for two levels at the same height | true and without effect: layer thicknesses are the model grid's, never 0 |
| GLM 3: `depth > 1e-30` is a hard test | named under "Not smooth, and exact" |
| GLM 4: name `_VIS_RH_MIN`, "a column of three levels" | HELD: `_VIS_HAZE_MIN`, "fewer than four levels" |

Found by the author before round 1: the record said that maxima kept over time never fall, which is false for a maximum by magnitude (vote V1); the docstring gave the gaps at 0.3 of a band as the largest ones, just beyond a threshold
they are larger; no test told the weight that any level counts from the largest of the weights; the derivatives of the routines without a switch were only tested to be finite.

Round 2, commit d076fe6a33, the change since round 1. codex (job 11949220): FIX. GLM (`_2`, the change pasted): SHIP, "No BUG, no new RISK"

| finding | outcome |
|---|---|
| codex 1: at night with 0.3 s of clear-sky sunshine (half of the band of 1 % of a step) the ratio goes 50, 25, 12.5 % call after call | true and no drift away from ICON: ICON writes 100 * 0 / 0.3 = 0 at once, the default approaches the same value |
| codex 2: with two equal logarithms the height inside the thin layer itself is that of its upper edge | HELD. The default takes both logarithms from `log1p` of the relative pressure difference now (vote V8), test inside the layer |
| codex 3: float32 loses a weight below 6e-8 also in `or_` and in `1 - step`: a mask of 1.5e-8 gives a duration of 0 instead of 9e-7 s | true and without effect: that is the outermost 1.4e-4 of a band, where the step is below 6e-8 and its slope 1800 times smaller than in the middle. Not changed (`icon_switches` is shared) |
| codex 4: the float32 probe hid values that are finite in one precision only | HELD for the probe: counted now, there is none |
| GLM NIT 1: no test reads the small weight itself in float32 | HELD, one more assertion |
| GLM NIT 2, 3: `_first` is computed twice in the lapse rate; the replacement value is not named at the call | the first is left (an output diagnostic, clearer as it is); the second is gone with vote V8 |

Round 3, commit f652cc325f, the change since round 2. codex (job 11949313): FIX. GLM (`_3`): SHIP, "The change is right".

| finding | outcome |
|---|---|
| codex 1: in float32 a pressure sought that is 1e8 times smaller than that of an unused layer below gives `log1p(-1)`, NaN | HELD. Layers below the pressure sought do not enter the logarithm now, test (0.001 Pa above a layer that starts at 65536 Pa) |
| codex 2, 3 (NIT): two sentences of this file, on the columns with w at 10 m/s and on the slope at the edge of a band | HELD, corrected |
| GLM (RISK): the change rests on `log1p` in float32 not being computed as `log(1 + x)` | the test inside the thin layer would show it; it passes (job 11949366) |
| GLM (NIT): `log_above`, `log_below` are not used at the default; an old line in HANDOFF | left, XLA drops them; corrected |

Round 4, commit 56d00a3eca. codex (job 11949342): FIX.

| finding | outcome |
|---|---|
| codex 1: in the 1 % of a layer where the lapse rate takes the layer above in part, a layer above that is 0.008 Pa thin is continued 6000 times its thickness downwards: 6140 K, -1.57 K/m instead of -0.0082 K/m | HELD in principle, no model grid has it (it needs a layer more than 100 times thinner than the next). The band is at most the thickness of the layer above now; for every other grid nothing changes. Test |
| codex 2: a layer whose upper edge is at 1e-35 Pa: the ratio of the pressures overflows float32, NaN | not changed (vote V11): no atmosphere has it. The limit is 3e-34 Pa for a pressure of 1e5 Pa below it |

GLM was not asked in round 4.

Round 5, commit e0de7838c4. codex (job 11949381): SHIP, "No BUG or RISK found within the stated atmospheric scope". GLM (`_5`): SHIP, "The change is right". GLM's NIT on the wording of codex 2 above is corrected; the comparison on the
head that it asks for is job 11949360. codex's NIT: `verdicts.txt` did not exist yet.

Round 6, commit 1cc8416e7e, this file only (the lines on rounds 3 to 5, votes V10 and V11, the jobs on e0de7838c4). codex (job 11949809): SHIP. GLM (`_6`): SHIP.

| finding | outcome |
|---|---|
| codex (NIT): vote V11 has the overflowing ratio the wrong way round | HELD, corrected (vote V19) |
| GLM (NIT): "the same with XLA's functions" (11949774) spans two jobs, only the comparison ran | HELD, corrected |
| GLM (RISK): `108 passed` of job 11949379 was entered before the job had ended | true; it ended with `108 passed in 855.89s`, `EXIT=0`, before the commit was pushed |

First audit (stage E) of 1cc8416e7e: no defect in the port, the oracle, the bank, the smooth default or the tests; not passed because settings of the float32 test and one guard were in no vote and this file had no closing list. Votes V12
to V23 and the closing list are the answer, together with the correction of V11; no code, test or bank file changed. Its jobs on that commit repeat the numbers above: 11949906 (`308 BITWISE, 0 differ`), 11949907 (`267 BITWISE, 41 differ`),
11949908 (`84 passed`), 11949909 to 11949913 (108 passed in five parts), 11949914 (`15760 passed, 4 skipped`), 11949918 and 11949919 (without AVX-512: `84 passed`, `108 passed`).

Round 7 covers this file only (what is listed in the last paragraph); its answers are `reviewE1_*`.

## OPEN FOR COORDINATOR

- Nothing open. Named in the pull request: stage C changed one existing function by two optional arguments (`inversion_level_weights(..., inversion_only=False, exact_heights=False)`, votes C5 and C27). (Stage A asked for `icon_cape_parcel.py` on the branch; that was the first merge of main, see "Evidence (stage B)".)

## HANDOFF

Branch `feat/icon2-nwp_opt_diag_wind_thermo` (pushed). Stages A, B and C are done. Stage D is done: rounds 1 to 4 changed the smooth default (see "Review record (stage D)"), the hard form is the one of stage B. The first audit asked for records only: votes V12 to V23 and the closing list of choices.
Nothing is wired into a model.

What there is
- `packages/atmosphere/legoesm/atmosphere/physics/icon_wind_thermo_diagnostics.py`: fifteen functions, five widths, `ICON_WIND_THERMO_DIAG_HARD_LIMIT`, `__physics_contract__`, `__param_spec__` (nothing trainable), registered in
  `param_collector.SPEC_MODULES` directly after `"legoesm.atmosphere.physics.tofd"`.
- `icon_nwp_util_phys.inversion_level_weights`: two new optional arguments, `inversion_only` and `exact_heights`, default unchanged.
- `port/compare_port.py` (54 planted changes), `port/smooth_gaps.py` (table of gaps); `tests/atmosphere/test_icon_wind_thermo_diag_oracle.py`, `tests/atmosphere/test_icon_wind_thermo_diag_smooth.py`,
  `tests/atmosphere/icon_wind_thermo_diag_smooth_gaps.json`.
- `banked/`: seven cases, 400 columns, 588 arrays, 944 kB; names and settings under "Fixture design".
- `docs/icon_port/schemes/nwp_opt_diag_wind_thermo.json`: 15 rows ported, matched, differentiable and tested, 1 not applicable.
- Trees: edit `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_wind_thermo_edit`, jobs `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_wind_thermo_job` (detached). In the log directory
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_wind_thermo/`: `runB.sh "<message>" <tag> "<command>" ...` commits what is staged, pushes, moves the job tree and submits one job per command (`$B` = bank,
  `$C` = comparison script, `$F` = the fixed XLA flags); `go.sh "<message>"` does the same with the oracle job; `pr_body.md` is the draft of the pull request.

A change of a smooth form or of a width needs a new table: `python .physics-validator/icon_oracle/nwp_opt_diag_wind_thermo/port/smooth_gaps.py $B --write <json>` under `$F`, then copy it next to the test.

Next: the second audit (stage E). The final head, the reviewers' answers and the pull request are in `verdicts.txt` in the log directory.
