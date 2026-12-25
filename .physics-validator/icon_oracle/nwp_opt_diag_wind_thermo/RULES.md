# ICON wind, thermodynamic and convection diagnostics (nwp_opt_diag_wind_thermo) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage B** (hard-form JAX port, bit for bit ICON on the banked columns; the condition is in "The port (stage B)"). The smooth
differentiable default is stage C. The section `## HANDOFF` at the end is what the next stage reads first.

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

## Harness

| file | role |
|---|---|
| `extract.py` | the eighteen spans; both file sha256 pinned; also writes the pair of the control `r8k` |
| `stubs.f90`, `oracle_wrapper.f90` | storage-only framework types; BIND(C) entries |
| `fixtures.py` | fixture inputs (numpy; constants and saturation pressure come from the compiled library) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `selftest`, `uncovered`, `minmax` |
| `port/compare_port.py` | the JAX port against the bank, bitwise; `--mutants` plants one changed operation at a time |
| `scripts/cluster/icon_physics/build_run_opt_diag_wind_thermo_oracle.sbatch` | builds and runs everything; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | six `<case>.npz` (`in_*`, `set_*`, `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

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

Banked size: 915762 bytes for the six `.npz` files.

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

`packages/atmosphere/legoesm/atmosphere/physics/icon_wind_thermo_diagnostics.py`: ICON's exact arithmetic and evaluation order, no smoothing yet.
It equals the compiled ICON bit for bit in all 22 outputs of the 280 banked columns, eager and under jit, on this condition: x64, glibc's `exp`, `log`, `sin`, `asin` and `pow` in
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
`IconWindThermoDiagConfig` holds ICON's four namelist settings; layer heights, pressures, thresholds and time steps are arguments without defaults. Which hydrometeors exist is
given by the arrays passed, not by scheme numbers. ICON's PARAMETERs and literals are module constants. Reused: `icon_cape_parcel.icon_vertical_integral` (the three layer integrals),
`icon_esat_water`; `icon_nwp_util_phys.inversion_height_index`; `icon_switches.fmax_gf10`, `fmin_gf10`; `constants.*_icon`. No constant was added and no existing file outside this unit was changed.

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
| D18 ceiling | - | `ceiling_tie`, `ceiling_total_tie`, `ceiling_overlap`, `ceiling_highest`, `ceiling_first_level` | - |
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

The module as shipped (XLA's functions, default flags, x64, CPU; job 11943377): 230 of 264 arrays are bitwise, the other 34 differ in their last digits. No banked output
jumps, so no comparison with a visible effect falls on the other side. Largest differences: visibility 1.4e-9 m, clear-sky sunshine 6.0e-11 s, helicity 2.3e-13 m2/s2, wind shear 3.6e-15 m/s, lapse rate 2.8e-17 K/m, relative sunshine 1.4e-14 %.
Eager, only the sunshine and the visibility differ: their functions are XLA's.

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

Main was merged into the branch once, at `2ce4aa0bdd` (the coordinator's permission of 2026-12-24 19:42, no conflict), for `icon_cape_parcel.py`. The oracle job ran again on the merged head: job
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
## UNCOVERED

Measured by gcov (`banked/uncovered.txt`). Nine executable lines never ran:
- `compute_field_lpi` :1194, :1366, :1443, :1506: four calls of `finish` (no graupel, failed allocation, wrong neighbour list). Framework.
- `esat_water` :4053, the value 0 up to 1e-6 K above `c4les` (35.86 K, IFS coefficients 32.19 K): not reachable near the ground; covered by the bank of `nwp_cape_parcel`, whose port is reused.
- `vert_integral_vec_1d` :5958, :5989-5991: heights above sea level, and rescaling to the full thickness. `compute_field_srh` uses neither; covered by the same bank.

72 branch outcomes were never taken. 60 of them are the compiler's own tests: entry code of assumed-shape and optional arguments on the
`SUBROUTINE` statements, `UBOUND` (:328), `ALLOCATE`/`DEALLOCATE` (:1364, :1365, :1504, :1505, :1541) and `MAXVAL` over an empty or NaN list (:5770). The
other twelve belong to the lines above (:1192, :1442, :4050, :5955, :5958, :5987, :5989, :5990) and to `vert_integral_vec_1d` :5983, a mean over a layer of thickness 0,
which `compute_field_srh` meets only if a shear layer lies wholly above the model top.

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
| P17 | closed-form tests to 1e-12 relative, no absolute tolerance, exact for heights taken from a level; 1e-8 for the fog visibility (A) / 1e-12 there too (B) | A, then B | A | B | B |
| P18 | the ceiling's scan starts from the lowest layer (A) / other (B) | A | A | A | A |
| P19 | a level number of a column without shallow convection is replaced by 0 before the lookup (A) / other (B) | A | A | A | A |
| P20 | a sixth banked case, `low_start` (A) / other (B) | A | A | A | A |

Asked with review rounds 2 and 3 (codex jobs 11943302 and 11943693; `reviewB2_glm.txt`, GLM queue request `nwp_opt_diag_wind_thermo_reviewB_2`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| P21 | a column of three levels: lapse rate 0, as ICON's empty search gives (A) / raise (B) | A | A | A | A |
| P22 | `icon_w_ctmax` as a scan in ICON's order, for the sign of a zero (A) / `jnp.max` (B) | A | A | A | A |
| P23 | `kstart` has no default (A) / default 0 (B) | A | A | A | A |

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
## OPEN FOR COORDINATOR

Nothing open. (Stage A asked for `icon_cape_parcel.py` on the branch; main was merged once with the coordinator's permission, see "Evidence (stage B)".)

## HANDOFF

Branch `feat/icon2-nwp_opt_diag_wind_thermo` (pushed). Stages A and B are done: the compiled oracle with six banked cases, and the hard-form port, bit for bit ICON on all of them. Nothing is
registered, wired or changed outside the new files, but for the scheme's JSON.

What there is
- `packages/atmosphere/legoesm/atmosphere/physics/icon_wind_thermo_diagnostics.py`: fifteen functions, no smoothing, no `__physics_contract__`, no `__param_spec__` yet.
- `port/compare_port.py` with 54 planted changes; `tests/atmosphere/test_icon_wind_thermo_diag_oracle.py`: bitwise run, mutants, closed forms, batch shapes, refused settings.
- `banked/`: six cases, 280 columns, 504 arrays, 916 kB; names and settings under "Fixture design".
- `docs/icon_port/schemes/nwp_opt_diag_wind_thermo.json`: 15 rows ported, `oracle_match` and `tested`; `differentiable` stays false until stage C.
- Trees: edit `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_wind_thermo_edit`, jobs `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_wind_thermo_job` (detached). In
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_wind_thermo/`: `runB.sh "<message>" <tag> "<command>" ...` commits what is staged, pushes, moves the job tree and submits one job
  per command (`$B` = bank, `$C` = comparison script, `$F` = the fixed XLA flags); `go.sh "<message>"` does the same with the oracle job.

Stage C, in this order
1. Width fields in `IconWindThermoDiagConfig`, `ICON_WIND_THERMO_DIAG_HARD_LIMIT`; `compare_port.routines` builds its configuration in one place (`cfg`): put the hard limit there. Functions without a `config`
   argument need one, last. The switches on model state are listed under "Translation rules"; `icon_switches.Switches` and the helpers of `icon_cape_parcel.py` show the pattern (private there).
2. Where the hard form has no finite derivative: `sqrt` at 0 (both overlaps and the charge in the LPI, shear speed in the helicity, wind difference in the visibility); `C**0.88` and `C**0.75` at 0;
   `asin` at a zenith sun; 0/0 of the storm motion without shear (rule D15: the smooth form must be finite); the NaN that `icon_lapse_rate` uses for "not found".
3. Level choices on model state are in one helper, `_lowest` (ceiling, lapse rate; the wind shear uses it on fixed heights): weights there cover them. Heights are fixed fields in ICON.
4. The updraft flag and the mask are booleans: a weight 0..1 in the smooth form lets the neighbour fraction and the duration carry a derivative. `_larger_magnitude` jumps by twice the value where
   the signs differ.
5. The visibility fit jumps at 40 and 98.2 % humidity (34 and 8 m); a ramp joins the pieces.
6. The inversion: `icon_nwp_util_phys.inversion_level_weights`.
7. Contract, parameter spec, `SPEC_MODULES` entry directly after `"legoesm.atmosphere.physics.tofd"`. The rule checks ran on `97ffc461b0` (job 11943177): red are only the missing contract, the missing
   spec, and `test_no_canonical_formula_reimpl[exner_potential_temperature]`, which is red on main too.
8. Recorded gaps must not come from numpy's own maths functions (processor-dependent); the scheme's tests have to pass `nocpu.sbatch` as well.

Reviews: see "Review record (stage B)". Open votes: none.
